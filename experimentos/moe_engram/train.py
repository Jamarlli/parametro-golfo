#!/usr/bin/env python3
"""Entrena MoE-Engram (MoE fino 32e + Engram/PLE + MorfoByte opcional) bajo el presupuesto de MiniGolfo."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from modeling_moe_engram import (
    MoEEngramConfig,
    MoEEngramForCausalLM,
    build_canon_table,
    build_morfobyte_table,
)
from optim import NorMuonAdamW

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


def digest(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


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
    cfg: MoEEngramConfig,
    model: MoEEngramForCausalLM,
    opt: NorMuonAdamW,
    total_steps: int,
    batch_rows: int,
) -> dict[str, int]:
    """Contabilidad conservadora de parámetros activos y FLOPs (F_tri + NS5)."""
    total_params = sum(p.numel() for p in model.parameters())
    d = cfg.hidden_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    n_layers = cfg.num_hidden_layers
    tokens = total_steps * batch_rows * CTX_LEN

    # Embedding/head compartida (tie_word_embeddings=True): 1x V*d para salida
    p_mat_active = VOCAB_SIZE * d
    p_1d = d  # norm final

    for layer in model.layers:
        # Atención GQA
        p_mat_active += 2 * d * (q_dim + kv_dim)
        p_1d += 2 * d + 2 * cfg.head_dim
        # Router + MoE activos (top_k + shared)
        p_mat_active += cfg.n_routed_experts * d
        p_mat_active += 3 * d * cfg.moe_intermediate_size * (cfg.num_experts_per_tok + cfg.n_shared_experts)
        # Engram o PLE proyecciones lineales (todas activas por token)
        if layer.engram is not None:
            p_mat_active += layer.engram.w_k.weight.numel() + layer.engram.w_v.weight.numel()
            p_1d += layer.engram.conv_w.numel() + 1
        if layer.ple is not None:
            p_mat_active += (
                layer.ple.w_read.weight.numel()
                + layer.ple.w_gate.weight.numel()
                + layer.ple.w_out.weight.numel()
            )

    # MorfoByte proyección lineal (activa por token)
    if model.morfobyte is not None:
        p_mat_active += model.morfobyte.proj.weight.numel()
        p_1d += 1

    active_params = p_mat_active + p_1d
    router_reserve = n_layers * (6 * cfg.num_experts_per_tok * d + 512)
    engram_conv_flops = sum(6 * 4 * d for l in model.layers if l.engram is not None)
    f_tri_per_tok = 6 * p_mat_active + 6 * n_layers * q_dim * (CTX_LEN + 1) + router_reserve + engram_conv_flops

    flops_6nd = 6 * active_params * tokens
    flops_ftri = f_tri_per_tok * tokens
    flops_ns5 = opt.ns5_flops_per_step() * total_steps

    return {
        "parametros": int(total_params),
        "parametros_activos": int(active_params),
        "tokens": int(tokens),
        "f_tri_per_tok": int(f_tri_per_tok),
        "flops_6nd": int(flops_6nd),
        "flops_ftri": int(flops_ftri),
        "flops_optimizer_ns5": int(flops_ns5),
        "flops_ftri_mas_ns5": int(flops_ftri + flops_ns5),
    }


def max_steps_for_budget(f_tri_per_tok: int, batch_rows: int, target_flops: int = 294_000_000_000_000_000) -> int:
    """Calcula el máximo de pasos para quedar con margen por debajo de 3e17 FLOPs."""
    return int(target_flops // (f_tri_per_tok * batch_rows * CTX_LEN))


def save_hf_checkpoint(model: MoEEngramForCausalLM, out_dir: Path, tokenizer_dir: Path) -> None:
    """Guarda checkpoint HF autocontenido en BF16 (con e_score_correction_bias en FP32) + auto_map."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = MoEEngramConfig.from_dict(model.config.to_dict())
    cfg.auto_map = {
        "AutoConfig": "modeling_moe_engram.MoEEngramConfig",
        "AutoModelForCausalLM": "modeling_moe_engram.MoEEngramForCausalLM",
    }
    cfg.torch_dtype = "bfloat16"

    export = MoEEngramForCausalLM(cfg).to(torch.bfloat16)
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

    # Copiar código del modelo para trust_remote_code=True
    shutil.copyfile(Path(__file__).with_name("modeling_moe_engram.py"), out_dir / "modeling_moe_engram.py")

    tok_src = tokenizer_dir / "tokenizer.json"
    shutil.copyfile(tok_src, out_dir / "tokenizer.json")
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
    ap.add_argument("--ngram-mode", choices=("none", "engram", "ple"), default="engram")
    ap.add_argument("--morfobyte", action="store_true")
    ap.add_argument("--batch-rows", type=int, default=64)
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--pasos", type=int, default=0, help="0 = run completo bajo presupuesto 2.94e17 FLOPs")
    ap.add_argument("--semilla", type=int, default=101)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--tokenizador", type=Path, default=TOKENIZADOR_OFICIAL)
    ap.add_argument("--sin-checkpoints", action="store_true")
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

    tok_json = args.tokenizador / "tokenizer.json"
    cfg = MoEEngramConfig(
        ngram_mode=args.ngram_mode,
        use_morfobyte=bool(args.morfobyte),
        engram_layers=(1, 5),
        ple_dim=32,
        ngram_head_dim=32 if args.ngram_mode == "engram" else 24,
    )
    model = MoEEngramForCausalLM(cfg).to(device)
    if model.ngram_mem is not None:
        model.ngram_mem.set_canon_table(build_canon_table(tok_json, VOCAB_SIZE, 1, 0))
    if model.morfobyte is not None:
        tbl, cnt = build_morfobyte_table(tok_json, VOCAB_SIZE, cfg.morfobyte_buckets, cfg.morfobyte_max_ngrams, 1, 0)
        model.morfobyte.set_morfobyte_table(tbl, cnt)
    model.train()

    opt = NorMuonAdamW(model)

    # Calcular pasos máximos para quedar bajo 2.94e17 FLOPs (< 3e17 con margen)
    probe = compute_accounting(cfg, model, opt, 1, args.batch_rows)
    full_steps = max_steps_for_budget(probe["f_tri_per_tok"], args.batch_rows, target_flops=294_000_000_000_000_000)
    total_steps = args.pasos if args.pasos > 0 else full_steps
    parcial = args.pasos > 0 and args.pasos != full_steps

    acct = compute_accounting(cfg, model, opt, total_steps, args.batch_rows)
    if acct["flops_ftri"] > MAX_FLOPS:
        raise ValueError(f"Fuera de presupuesto: F_tri={acct['flops_ftri']:.3e} > 3.0e17")

    warmup_steps = max(1, int(full_steps * 0.02))
    grad_accum = args.batch_rows // args.micro_batch
    milestone_map = {max(1, round(full_steps * frac)): name for frac, name in CORTES_OFICIALES}
    if parcial:
        milestone_map = {total_steps: "ck_100"}

    args.salida.mkdir(parents=True, exist_ok=True)
    log_path = args.salida / "log.jsonl"
    row_iter = _iter_rows_hf(REVISION_DATOS)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    losses_tail: list[float] = []
    print(
        f"[moe-engram mode={args.ngram_mode} morfo={args.morfobyte}] device={device} "
        f"steps={total_steps}/{full_steps} batch={args.micro_batch}x{grad_accum}={args.batch_rows} "
        f"params={acct['parametros']:,} active={acct['parametros_activos']:,} "
        f"tokens={acct['tokens']:,} F_tri={acct['flops_ftri']:.3e}",
        flush=True,
    )

    for step in range(1, total_steps + 1):
        lr_scale = cosine_lr_scale(step - 1, full_steps, warmup_steps, 0.1)
        opt.set_lr_scale(lr_scale)
        step_loss = 0.0

        for _ in range(grad_accum):
            x, y = next_batch(row_iter, args.micro_batch, device)
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if device.type == "cuda"
                else contextlib.nullcontext()
            )
            with amp_ctx:
                logits = model(input_ids=x, use_cache=False).logits
                loss = F.cross_entropy(logits.float().view(-1, VOCAB_SIZE), y.view(-1))
            (loss / grad_accum).backward()
            step_loss += float(loss.detach().item()) / grad_accum

        if not math.isfinite(step_loss):
            raise FloatingPointError(f"Loss no finita en paso {step}: {step_loss}")

        opt.clip_grads(1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

        gamma = moe_gamma_schedule(step, full_steps, 1e-3)
        model.update_moe_balance(gamma)

        losses_tail.append(step_loss)
        if len(losses_tail) > 50:
            losses_tail.pop(0)

        if step == 1 or step % 50 == 0 or step == total_steps:
            elapsed = time.perf_counter() - t0
            tok_s = (step * args.batch_rows * CTX_LEN) / max(elapsed, 1e-6)
            rec = {
                "step": step,
                "loss": round(step_loss, 5),
                "loss_ma50": round(sum(losses_tail) / len(losses_tail), 5),
                "lr_scale": round(lr_scale, 5),
                "tok_s": round(tok_s, 1),
                "elapsed_s": round(elapsed, 1),
            }
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"  paso {step:>5}/{total_steps} | loss={step_loss:.4f} (ma50={rec['loss_ma50']:.4f}) "
                f"| lr={lr_scale:.4f} | {tok_s:,.0f} tok/s",
                flush=True,
            )

        if not args.sin_checkpoints and step in milestone_map:
            ck = milestone_map[step]
            save_hf_checkpoint(model, args.salida / ck, args.tokenizador)
            print(f"  guardado {args.salida / ck}", flush=True)

    elapsed_s = time.perf_counter() - t0
    vram_gb = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
    resumen = {
        "modelo": f"moe-engram-{args.ngram_mode}" + ("-morfobyte" if args.morfobyte else ""),
        "ngram_mode": args.ngram_mode,
        "morfobyte": bool(args.morfobyte),
        "parcial": parcial,
        "semilla": args.semilla,
        "revision": REVISION_DATOS,
        "pasos": total_steps,
        "pasos_completos": full_steps,
        "loss_final": round(losses_tail[-1], 6),
        "loss_ma50": round(sum(losses_tail) / len(losses_tail), 6),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "horas_gpu": round(elapsed_s / 3600.0, 6),
        "tokens_por_s": round(acct["tokens"] / max(elapsed_s, 1e-6), 1),
        "vram_max_gb": round(vram_gb, 3),
        **acct,
    }
    (args.salida / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Resumen escrito en {args.salida / 'resumen.json'}", flush=True)


if __name__ == "__main__":
    main()
