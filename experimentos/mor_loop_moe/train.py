#!/usr/bin/env python3
"""Entrena MoR-Loop-MoE (Mixture-of-Recursions sobre LOOM-MoE) bajo el presupuesto de MiniGolfo."""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

sys.path.append(str(Path(__file__).resolve().parents[1] / "moe_engram"))
from optim import NorMuonAdamW  # noqa: E402
from resume_utils import (  # noqa: E402
    capture_rng_state,
    cleanup_resume_checkpoints,
    iter_rows_500k,
    load_resume_checkpoint,
    restore_rng_state,
    save_resume_checkpoint,
)

from modeling_mor_loop_moe import MoRLoopMoEConfig, MoRLoopMoEForCausalLM  # noqa: E402

RAIZ_REPO = Path(__file__).resolve().parents[2]
TOKENIZADOR_OFICIAL = RAIZ_REPO / "tokenizer" / "spanislm-16k-baseline"
DATASET_OFICIAL = "rubenfb23/parametro-golfo-train"
REVISION_DATOS = "afaac338583a34e7437504a26f2bfb12f7424285"
VOCAB_SIZE = 16384
CTX_LEN = 1000
MAX_FLOPS = 3 * 10**17
CORTES_OFICIALES = (
    (0.10, "ck_010"),
    (0.25, "ck_025"),
    (0.50, "ck_050"),
    (0.75, "ck_075"),
    (1.00, "ck_100"),
)


def cosine_lr_scale(step_0idx: int, total_steps: int, warmup_steps: int, min_lr_ratio: float = 0.1) -> float:
    if step_0idx < warmup_steps:
        return (step_0idx + 1) / max(1, warmup_steps)
    if step_0idx >= total_steps:
        return min_lr_ratio
    progress = min(1.0, (step_0idx - warmup_steps) / max(1, total_steps - warmup_steps - 1))
    return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))


def moe_gamma_schedule(step_1idx: int, total_steps: int, gamma_init: float = 1e-3) -> float:
    frac = step_1idx / max(1, total_steps)
    if frac <= 0.70:
        return gamma_init
    if frac >= 0.80:
        return 0.0
    return gamma_init * (0.80 - frac) / 0.10


def compute_accounting(
    cfg: MoRLoopMoEConfig,
    model: MoRLoopMoEForCausalLM,
    opt: NorMuonAdamW,
    total_steps: int,
    batch_rows: int,
    effective_loops: float | None = None,
) -> dict[str, int | float]:
    """Contabilidad conservadora de FLOPs para MoR-Loop-MoE.

    Nota: la atención se contabiliza sobre max_loops (conservador, ya que K/V cubren toda la secuencia),
    mientras que el bloque MoE del núcleo escala con effective_loops (por defecto target_mean_loops + 0.10 de margen).
    """
    total_params = sum(p.numel() for p in model.parameters())
    d = cfg.hidden_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    n_outer = cfg.num_prelude_layers + cfg.num_epilogue_layers
    n_core = cfg.num_core_layers
    eff_loops = float(effective_loops if effective_loops is not None else min(cfg.max_loops, cfg.target_mean_loops + 0.10))
    tokens = total_steps * batch_rows * CTX_LEN

    attn_layers = n_outer + n_core * cfg.max_loops
    p_mat_active = VOCAB_SIZE * d
    p_1d = 2 * d

    # Atención en todas las capas efectivas (conservador)
    p_mat_active += attn_layers * (2 * d * (q_dim + kv_dim))
    p_1d += attn_layers * (2 * d + 2 * cfg.head_dim)

    # MoE en preludio + epílogo (100% de tokens)
    p_mat_active += n_outer * (
        cfg.n_outer_experts * d + 3 * d * cfg.moe_intermediate_size * (cfg.num_experts_per_tok + cfg.n_shared_experts)
    )
    # MoE en núcleo (escala con eff_loops)
    core_moe_per_loop = n_core * (
        cfg.n_core_experts * d + 3 * d * cfg.moe_intermediate_size * (cfg.num_experts_per_tok + cfg.n_shared_experts)
    )
    p_mat_active_eff = p_mat_active + int(round(eff_loops * core_moe_per_loop))
    p_mat_active_eff += (cfg.max_loops - 1) * d  # depth routers

    active_params = p_mat_active_eff + p_1d
    eff_total_layers = n_outer + n_core * eff_loops
    router_reserve = int(round(eff_total_layers * (6 * cfg.num_experts_per_tok * d + 512)))
    f_tri_per_tok = 6 * p_mat_active_eff + 6 * attn_layers * q_dim * (CTX_LEN + 1) + router_reserve

    flops_6nd = 6 * active_params * tokens
    flops_ftri = f_tri_per_tok * tokens
    flops_ns5 = opt.ns5_flops_per_step() * total_steps

    return {
        "parametros": int(total_params),
        "parametros_activos": int(active_params),
        "effective_loops_assumed": round(eff_loops, 3),
        "tokens": int(tokens),
        "f_tri_per_tok": int(f_tri_per_tok),
        "flops_6nd": int(flops_6nd),
        "flops_ftri": int(flops_ftri),
        "flops_optimizer_ns5": int(flops_ns5),
        "flops_ftri_mas_ns5": int(flops_ftri + flops_ns5),
    }


def max_steps_for_budget(f_tri_per_tok: int, batch_rows: int, target_flops: int = 294_000_000_000_000_000) -> int:
    return int(target_flops // (f_tri_per_tok * batch_rows * CTX_LEN))


def save_hf_checkpoint(model: MoRLoopMoEForCausalLM, out_dir: Path, tokenizer_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = MoRLoopMoEConfig.from_dict(model.config.to_dict())
    cfg.auto_map = {
        "AutoConfig": "modeling_mor_loop_moe.MoRLoopMoEConfig",
        "AutoModelForCausalLM": "modeling_mor_loop_moe.MoRLoopMoEForCausalLM",
    }
    cfg.torch_dtype = "bfloat16"

    export = MoRLoopMoEForCausalLM(cfg).to(torch.bfloat16)
    src_sd = {}
    for k, v in model.state_dict().items():
        t = v.detach().cpu()
        if not t.is_floating_point() or k.endswith("e_score_correction_bias"):
            src_sd[k] = t.to(torch.float32) if t.is_floating_point() else t
        else:
            src_sd[k] = t.to(torch.bfloat16)
    for m in export.modules():
        if hasattr(m, "e_score_correction_bias"):
            m.e_score_correction_bias = m.e_score_correction_bias.to(torch.float32)
    export.load_state_dict(src_sd, strict=True)
    export.tie_weights()
    export.save_pretrained(out_dir, safe_serialization=True)

    shutil.copyfile(Path(__file__).with_name("modeling_mor_loop_moe.py"), out_dir / "modeling_mor_loop_moe.py")
    shutil.copyfile(tokenizer_dir / "tokenizer.json", out_dir / "tokenizer.json")
    tok_cfg = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": "<bos>",
        "eos_token": "<eos>",
        "clean_up_tokenization_spaces": False,
    }
    (out_dir / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2) + "\n", encoding="utf-8")


def _iter_rows_hf(revision: str):
    for shard in range(4):
        path = hf_hub_download(
            DATASET_OFICIAL,
            f"data/train-{shard:05d}-of-00004.parquet",
            repo_type="dataset",
            revision=revision,
        )
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=1024, columns=["tokens"]):
            col = batch.column("tokens")
            flat = col.flatten().to_numpy(zero_copy_only=False)
            arr = flat.reshape(len(col), -1)
            for row in arr:
                yield np.asarray(row[: CTX_LEN + 1], dtype=np.int64)


def next_batch(row_iter, batch_size: int, device: torch.device):
    rows = np.stack([next(row_iter) for _ in range(batch_size)], axis=0)
    t = torch.from_numpy(rows).to(device=device, dtype=torch.long)
    return t[:, :-1].contiguous(), t[:, 1:].contiguous()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-loops", type=int, default=3)
    ap.add_argument("--target-mean-loops", type=float, default=1.45)
    ap.add_argument("--depth-loss-weight", type=float, default=0.05)
    ap.add_argument("--batch-rows", type=int, default=64)
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--pasos", type=int, default=0)
    ap.add_argument("--semilla", type=int, default=101)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--tokenizador", type=Path, default=TOKENIZADOR_OFICIAL)
    ap.add_argument("--sin-checkpoints", action="store_true")
    ap.add_argument("--reanudar", action="store_true")
    ap.add_argument("--guardar-cada-seg", type=int, default=900)
    ap.add_argument("--guardar-cada-pasos", type=int, default=500)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.micro_batch <= 0 or args.batch_rows % args.micro_batch != 0:
        raise ValueError(f"--micro-batch ({args.micro_batch}) debe dividir a --batch-rows ({args.batch_rows})")

    random.seed(args.semilla)
    np.random.seed(args.semilla)
    torch.manual_seed(args.semilla)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.semilla)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    cfg = MoRLoopMoEConfig(
        max_loops=args.max_loops,
        target_mean_loops=args.target_mean_loops,
        depth_loss_weight=args.depth_loss_weight,
    )
    model = MoRLoopMoEForCausalLM(cfg).to(device)
    model.train()

    opt = NorMuonAdamW(model)
    probe = compute_accounting(cfg, model, opt, 1, args.batch_rows)
    full_steps = max_steps_for_budget(probe["f_tri_per_tok"], args.batch_rows, target_flops=294_000_000_000_000_000)
    total_steps = args.pasos if args.pasos > 0 else full_steps
    parcial = args.pasos > 0 and args.pasos != full_steps

    acct = compute_accounting(cfg, model, opt, total_steps, args.batch_rows)
    if acct["flops_ftri"] > MAX_FLOPS:
        raise RuntimeError(f"Presupuesto excedido: flops_ftri={acct['flops_ftri']} > {MAX_FLOPS}")

    print(
        f"[mor-loop-moe] max_loops={cfg.max_loops} target_loops={cfg.target_mean_loops} "
        f"pasos={total_steps} tokens={acct['tokens']:,} "
        f"activos={acct['parametros_activos']:,} totales={acct['parametros']:,} "
        f"FLOPs={acct['flops_ftri']:.3e}",
        flush=True,
    )

    grad_accum = args.batch_rows // args.micro_batch
    warmup_steps = max(20, int(round(0.03 * total_steps)))
    args.salida.mkdir(parents=True, exist_ok=True)

    cortes = {}
    if not args.sin_checkpoints and not parcial:
        for frac, nombre in CORTES_OFICIALES:
            cortes[max(1, int(round(frac * total_steps)))] = nombre

    start_step = 0
    elapsed_prev = 0.0
    losses: list[float] = []
    mean_loops_hist: list[float] = []
    resume_state, resume_path = load_resume_checkpoint(args.salida)
    if resume_state is not None:
        if resume_state.get("full_steps") != full_steps or resume_state.get("batch_rows") != args.batch_rows:
            raise ValueError(f"Checkpoint incompatible en {resume_path}")
        model.load_state_dict(resume_state["model"], strict=True)
        opt.load_state_dict(resume_state["opt"])
        start_step = int(resume_state["step"])
        elapsed_prev = float(resume_state.get("elapsed_s", 0.0))
        losses = list(resume_state.get("losses_tail", []))[-50:]
        mean_loops_hist = list(resume_state.get("loops_tail", []))[-50:]
        restore_rng_state(resume_state.get("rng"))
        print(f"[reanudar] retomando desde paso {start_step}/{total_steps} ({resume_path.name})", flush=True)

    row_iter = iter_rows_500k(DATASET_OFICIAL, REVISION_DATOS, CTX_LEN, skip_rows=start_step * args.batch_rows)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    last_resume_save = t0
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )

    for step in range(start_step + 1, total_steps + 1):
        lr_scale = cosine_lr_scale(step - 1, total_steps, warmup_steps, min_lr_ratio=0.1)
        opt.set_lr_scale(lr_scale)

        step_loss = 0.0
        step_loops = 0.0
        for _ in range(grad_accum):
            xb, yb = next_batch(row_iter, args.micro_batch, device)
            with amp_ctx:
                logits = model(xb).logits
                ce = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE).float(), yb.reshape(-1))
                loss = ce + float(cfg.depth_loss_weight) * model.last_depth_aux_loss
            (loss / grad_accum).backward()
            step_loss += ce.item() / grad_accum
            step_loops += model.last_mean_loops / grad_accum

        opt.clip_grads(1.0)
        opt.step()
        opt.zero_grad()
        model.update_moe_balance(moe_gamma_schedule(step, total_steps))
        losses.append(step_loss)
        mean_loops_hist.append(step_loops)
        if len(losses) > 50:
            losses.pop(0)

        if step == 1 or step % 100 == 0 or step == total_steps:
            dt = elapsed_prev + (time.perf_counter() - t0)
            tok_s = (step * args.batch_rows * CTX_LEN) / max(dt, 1e-6)
            ma50 = sum(losses) / len(losses)
            loops_ma50 = sum(mean_loops_hist[-50:]) / len(mean_loops_hist[-50:])
            print(
                f"step {step:5d}/{total_steps} | ce={step_loss:.4f} ma50={ma50:.4f} "
                f"| loops={loops_ma50:.2f} | lr_s={lr_scale:.3f} | {tok_s:,.0f} tok/s | {dt/60:.1f} min",
                flush=True,
            )

        saved_cut = False
        if step in cortes:
            ck_name = cortes[step]
            print(f"[checkpoint] guardando {ck_name} en paso {step}...", flush=True)
            save_hf_checkpoint(model, args.salida / ck_name, args.tokenizador)
            saved_cut = True

        if not args.sin_checkpoints and step < total_steps and (
            saved_cut
            or (args.guardar_cada_pasos > 0 and step % args.guardar_cada_pasos == 0)
            or (args.guardar_cada_seg > 0 and (time.perf_counter() - last_resume_save) >= args.guardar_cada_seg)
        ):
            save_resume_checkpoint(
                args.salida,
                {
                    "step": step,
                    "full_steps": full_steps,
                    "batch_rows": args.batch_rows,
                    "elapsed_s": elapsed_prev + (time.perf_counter() - t0),
                    "losses_tail": list(losses),
                    "loops_tail": list(mean_loops_hist[-50:]),
                    "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "opt": opt.state_dict(),
                    "rng": capture_rng_state(),
                },
            )
            last_resume_save = time.perf_counter()
            print(f"  [resume] checkpoint guardado en paso {step}", flush=True)

    total_sec = elapsed_prev + (time.perf_counter() - t0)
    ma50 = sum(losses) / len(losses) if losses else 0.0
    mean_loops_real = sum(mean_loops_hist) / max(1, len(mean_loops_hist))
    acct_real = compute_accounting(cfg, model, opt, total_steps, args.batch_rows, effective_loops=mean_loops_real)
    vram_gb = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
    resumen = {
        "modelo": "mor-loop-moe",
        "max_loops": cfg.max_loops,
        "target_mean_loops": cfg.target_mean_loops,
        "mean_loops_real": round(mean_loops_real, 4),
        "flops_ftri_real": acct_real["flops_ftri"],
        "semilla": args.semilla,
        "revision": REVISION_DATOS,
        "filas_repetidas": max(0, total_steps * args.batch_rows - 500_000),
        "pasos": total_steps,
        "parcial": parcial,
        "loss_final": losses[-1] if losses else 0.0,
        "loss_ma50": ma50,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "segundos": round(total_sec, 1),
        "horas_gpu": round(total_sec / 3600.0, 6),
        "tokens_por_s": round(acct["tokens"] / max(total_sec, 1e-6), 1),
        "vram_max_gb": round(vram_gb, 3),
        **acct,
    }
    (args.salida / "resumen.json").write_text(json.dumps(resumen, indent=2) + "\n", encoding="utf-8")
    cleanup_resume_checkpoints(args.salida)
    print(f"[fin] loss_ma50={ma50:.4f} loops_real={mean_loops_real:.2f} en {total_sec/60:.1f} min -> {args.salida}", flush=True)


if __name__ == "__main__":
    main()
