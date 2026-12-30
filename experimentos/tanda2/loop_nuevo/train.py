#!/usr/bin/env python3
"""Entrenamiento de LoopedTransformer sobre el dataset oficial de Parámetro Golfo.

Ejemplos desde la raíz del repo:
  # Loop puro estilo Inkling (2 prelude + 3 core x K=3 + 1 coda = 12L efectivas, sin gating):
  python src/train.py --etapa minigolfo --salida resultados/minigolfo_loop_puro

  # Con RRT (LoRA por iteración k, opcional):
  python src/train.py --etapa minigolfo --lora-rank 16 --salida resultados/minigolfo_loop_rrt16

  # Prueba corta de 40 pasos:
  python src/train.py --pasos 40 --lora-rank 16 --salida resultados/prueba40
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import shutil
import time
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from configuration_loop_nuevo import LoopNuevoConfig
from model import LoopedTransformer, n_executed_params, n_params
from modeling_loop_nuevo import LoopNuevoForCausalLM

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[2]
DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
TOKENIZER_URL = (
    "https://raw.githubusercontent.com/SpaniSLM/parametro-golfo/main/"
    "tokenizer/spanislm-16k-baseline/tokenizer.json"
)
TOKENIZER_SHA256 = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"

STAGES = {
    "minigolfo": {
        "flops_budget": 6 * 97_638_912 * 499_968_000,
        "max_tokens": 500_000_000,
        "ficheros": 1,
    },
    "golfo": {
        "flops_budget": 6 * 97_638_912 * 2_000_000_000,
        "max_tokens": 2_000_000_000,
        "ficheros": 4,
    },
}
VOCAB, CTX, BATCH, SEED = 16384, 1000, 128, 101
LR, BETAS, WEIGHT_DECAY, CLIP, WARMUP, FLOOR = 6e-4, (0.9, 0.95), 0.1, 1.0, 0.02, 0.1
CHECKPOINTS = (0.10, 0.25, 0.50, 0.75, 1.00)


def ensure_tokenizer(tok_path: Path) -> Path:
    """Usa `tok_path` si existe; si no, descarga y verifica por SHA-256 el tokenizador oficial."""
    if not tok_path.exists():
        tok_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(TOKENIZER_URL, tok_path)
    raw = tok_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    digest_lf = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    assert TOKENIZER_SHA256 in (digest, digest_lf), (
        f"SHA-256 inesperado en {tok_path}: {digest}"
    )
    return tok_path


def load_rows(stage: str) -> np.ndarray:
    parts = []
    for i in range(STAGES[stage]["ficheros"]):
        path = hf_hub_download(
            DATASET,
            f"data/train-{i:05d}-of-00004.parquet",
            repo_type="dataset",
            revision=REVISION,
        )
        col = pq.read_table(path, columns=["tokens"]).column("tokens").combine_chunks()
        parts.append(col.flatten().to_numpy().reshape(-1, CTX + 1))
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def lr_at(step: int, total: int, base_lr: float = LR) -> float:
    warm = max(int(total * WARMUP), 1)
    if step < warm:
        return base_lr * (step + 1) / warm
    t = (step - warm) / max(total - warm - 1, 1)
    return base_lr * (FLOOR + (1 - FLOOR) * 0.5 * (1 + math.cos(math.pi * min(t, 1))))


def _export_block_to_custom(layer_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Mapea claves estilo Qwen3 de `export_layer_tensors()` a `_ModernBlock` de `LoopNuevoForCausalLM`."""
    mapping = {
        "input_layernorm.weight": "ln1.weight",
        "post_attention_layernorm.weight": "ln2.weight",
        "self_attn.q_proj.weight": "q_proj.weight",
        "self_attn.k_proj.weight": "k_proj.weight",
        "self_attn.v_proj.weight": "v_proj.weight",
        "self_attn.o_proj.weight": "o_proj.weight",
        "self_attn.q_norm.weight": "q_norm.weight",
        "self_attn.k_norm.weight": "k_norm.weight",
        "mlp.gate_proj.weight": "gate_proj.weight",
        "mlp.up_proj.weight": "up_proj.weight",
        "mlp.down_proj.weight": "down_proj.weight",
    }
    return {dst: layer_sd[src] for src, dst in mapping.items()}


def _save_custom_hf(net: LoopedTransformer, out: Path, tok_path: Path) -> None:
    """Exporta L2/L3 a `LoopNuevoForCausalLM` con `auto_map` para evaluación exacta en `lm-eval`."""
    unrolled_core = net.lora_rank > 0 or net.per_loop_norm
    cfg = LoopNuevoConfig(
        vocab_size=net.vocab,
        hidden_size=net.width,
        intermediate_size=net.mlp,
        num_attention_heads=net.heads,
        num_key_value_heads=net.kv_heads,
        head_dim=net.head_dim,
        max_position_embeddings=net.cos.shape[0],
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        bos_token_id=0,
        eos_token_id=1,
        n_prelude=net.n_prelude,
        n_core=net.n_core,
        n_coda=net.n_coda,
        num_loops=net.num_loops,
        loop_order=net.loop_order,
        unrolled_core=unrolled_core,
        input_injection=net.input_injection,
        grt_gate=net.use_grt_gate,
        grt_noise_std=net.grt_noise_std,
    )
    sd: dict[str, torch.Tensor] = {
        "emb.weight": net.emb.weight.detach().cpu(),
        "ln.weight": net.ln.weight.detach().cpu(),
    }
    for i, block in enumerate(net.prelude):
        for k, v in _export_block_to_custom(block.export_layer_tensors()).items():
            sd[f"prelude.{i}.{k}"] = v
    if unrolled_core:
        idx = 0
        if net.loop_order == "block":
            for loop_idx in range(net.num_loops):
                for block in net.core:
                    for k, v in _export_block_to_custom(
                        block.export_layer_tensors(loop_idx)
                    ).items():
                        sd[f"core.{idx}.{k}"] = v
                    idx += 1
        else:
            for block in net.core:
                for loop_idx in range(net.num_loops):
                    for k, v in _export_block_to_custom(
                        block.export_layer_tensors(loop_idx)
                    ).items():
                        sd[f"core.{idx}.{k}"] = v
                    idx += 1
    else:
        for i, block in enumerate(net.core):
            for k, v in _export_block_to_custom(block.export_layer_tensors(0)).items():
                sd[f"core.{i}.{k}"] = v
    for i, block in enumerate(net.coda):
        for k, v in _export_block_to_custom(block.export_layer_tensors()).items():
            sd[f"coda.{i}.{k}"] = v
    if net.input_injection:
        sd["inject_norm.weight"] = net.inject_norm.weight.detach().cpu()
        for i, p in enumerate(net.inject_alpha):
            sd[f"inject_alpha.{i}"] = p.detach().cpu()
    if net.use_grt_gate:
        sd["grt_gate.weight"] = net.grt_gate.weight.detach().cpu()
        sd["grt_gate.bias"] = net.grt_gate.bias.detach().cpu()

    hf = LoopNuevoForCausalLM(cfg)
    missing, unexpected = hf.load_state_dict(sd, strict=True)
    assert not missing and not unexpected, (missing, unexpected)
    hf.save_pretrained(out)
    for fname in ("configuration_loop_nuevo.py", "modeling_loop_nuevo.py"):
        shutil.copy2(SCRIPT_DIR / fname, out / fname)
    PreTrainedTokenizerFast(
        tokenizer_file=str(tok_path),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    ).save_pretrained(out)


def save_hf(net: LoopedTransformer, out: Path, tok_path: Path) -> None:
    """Exporta a Qwen3ForCausalLM (base/L1) o LoopNuevoForCausalLM con auto_map (L2/L3)."""
    if net.needs_custom_hf:
        _save_custom_hf(net, out, tok_path)
        return

    cfg = Qwen3Config(
        vocab_size=net.vocab,
        hidden_size=net.width,
        intermediate_size=net.mlp,
        num_hidden_layers=net.effective_layers,
        num_attention_heads=net.heads,
        num_key_value_heads=net.kv_heads,
        head_dim=net.head_dim,
        hidden_act="silu",
        max_position_embeddings=net.cos.shape[0],
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
        rope_theta=10000.0,
        attention_bias=False,
        attention_dropout=0.0,
        bos_token_id=0,
        eos_token_id=1,
    )
    new: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": net.emb.weight.detach().cpu(),
        "model.norm.weight": net.ln.weight.detach().cpu(),
    }
    for i, layer_sd in enumerate(net.unrolled_layer_tensors()):
        prefix = f"model.layers.{i}."
        for k, v in layer_sd.items():
            new[prefix + k] = v

    hf = Qwen3ForCausalLM(cfg)
    missing, unexpected = hf.load_state_dict(new, strict=False)
    hf.tie_weights()
    assert not unexpected and set(missing) <= {"lm_head.weight"}, (missing, unexpected)
    hf.save_pretrained(out)
    PreTrainedTokenizerFast(
        tokenizer_file=str(tok_path),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    ).save_pretrained(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--etapa", choices=list(STAGES), default="minigolfo")
    ap.add_argument("--salida", type=Path, default=ROOT / "resultados" / "loop_puro")
    ap.add_argument(
        "--tokenizer",
        type=Path,
        default=ROOT / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json",
    )
    ap.add_argument("--microbatch", type=int, default=16)
    ap.add_argument("--pasos", type=int, help="prueba corta con este número de pasos")
    ap.add_argument("--no-compile", action="store_true")
    # Arquitectura estilo Inkling (25% prelude / 50% core x K / 25% coda)
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--kv-heads", type=int, default=12)
    ap.add_argument("--mlp", type=int, default=2048)
    ap.add_argument("--prelude", type=int, default=2)
    ap.add_argument("--core", type=int, default=3)
    ap.add_argument("--coda", type=int, default=1)
    ap.add_argument("--loops", type=int, default=3)
    ap.add_argument(
        "--lora-rank",
        type=int,
        default=0,
        help="0 = Loop puro, >0 = RRT LoRA por iteración",
    )
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--loop-order", choices=("block", "layer"), default="block")
    ap.add_argument(
        "--truncate-bptt",
        action="store_true",
        help="L1: detach de h antes de la última vuelta del core",
    )
    ap.add_argument(
        "--input-injection",
        action="store_true",
        help="L2: reinyección de x_pre en cada vuelta r >= 1 del core",
    )
    ap.add_argument(
        "--grt-gate",
        action="store_true",
        help="L3: puerta recurrente Linear(2*width, width) + sigmoide por vuelta del core",
    )
    ap.add_argument("--grt-noise-std", type=float, default=0.01)
    ap.add_argument("--opt", choices=("adamw", "muon"), default="adamw")
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--muon-lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    world, local = (
        int(os.environ.get("WORLD_SIZE", "1")),
        int(os.environ.get("LOCAL_RANK", "0")),
    )
    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl")
    main_rank = local == 0

    tok_path = ensure_tokenizer(args.tokenizer) if main_rank else args.tokenizer
    if world > 1:
        dist.barrier()

    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    net = LoopedTransformer(
        vocab=VOCAB,
        width=args.width,
        heads=args.heads,
        kv_heads=args.kv_heads,
        mlp=args.mlp,
        n_prelude=args.prelude,
        n_core=args.core,
        n_coda=args.coda,
        num_loops=args.loops,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        loop_order=args.loop_order,
        context=CTX,
        truncate_bptt=args.truncate_bptt,
        input_injection=args.input_injection,
        grt_gate=args.grt_gate,
        grt_noise_std=args.grt_noise_std,
    ).cuda()

    unique_p = n_params(net)
    exec_p = n_executed_params(net)

    stage_cfg = STAGES[args.etapa]
    if args.pasos is not None:
        total = args.pasos
    else:
        max_tokens_by_flops = stage_cfg["flops_budget"] // (6 * exec_p)
        tokens_target = min(max_tokens_by_flops, stage_cfg["max_tokens"])
        total = tokens_target // (BATCH * CTX)

    rows = load_rows(args.etapa)
    assert len(rows) >= total * BATCH, (
        f"Dataset tiene {len(rows)} filas, hacen falta {total * BATCH}"
    )

    if main_rank:
        extras = []
        if args.truncate_bptt:
            extras.append("truncate_bptt")
        if args.input_injection:
            extras.append("input_injection")
        if args.grt_gate:
            extras.append(f"grt_gate(noise={args.grt_noise_std})")
        extra_str = (" | " + "+".join(extras)) if extras else ""
        print(
            f"[LoopedTransformer] {args.prelude}+{args.core}x{args.loops}+{args.coda}={net.effective_layers}L | "
            f"SwiGLU({args.mlp})+RMSNorm+QKNorm | lora_rank={args.lora_rank}{extra_str} | "
            f"unique={unique_p:,} | executed={exec_p:,} | steps={total} ({total * BATCH * CTX:,} tokens)",
            flush=True,
        )

    ddp = (
        torch.nn.parallel.DistributedDataParallel(
            net, device_ids=[local], find_unused_parameters=args.truncate_bptt
        )
        if world > 1
        else None
    )
    forward = ddp or net
    if not args.no_compile:
        forward = torch.compile(forward)

    if args.opt == "muon":
        muon_params = [
            p
            for name, p in net.named_parameters()
            if p.dim() == 2 and name != "emb.weight"
        ]
        adam_decay = [
            p
            for name, p in net.named_parameters()
            if (p.dim() > 2 or name == "emb.weight")
        ]
        adam_rest = [p for p in net.parameters() if p.dim() < 2]
        opts: list[tuple[torch.optim.Optimizer, float]] = [
            (
                torch.optim.Muon(
                    muon_params,
                    lr=args.muon_lr,
                    weight_decay=WEIGHT_DECAY,
                    momentum=0.95,
                    nesterov=True,
                    adjust_lr_fn="match_rms_adamw",
                ),
                args.muon_lr,
            ),
            (
                torch.optim.AdamW(
                    [
                        {"params": adam_decay, "weight_decay": WEIGHT_DECAY},
                        {"params": adam_rest, "weight_decay": 0.0},
                    ],
                    lr=args.lr,
                    betas=BETAS,
                    fused=True,
                ),
                args.lr,
            ),
        ]
    else:
        decay = [p for p in net.parameters() if p.dim() >= 2]
        rest = [p for p in net.parameters() if p.dim() < 2]
        opts = [
            (
                torch.optim.AdamW(
                    [
                        {"params": decay, "weight_decay": WEIGHT_DECAY},
                        {"params": rest, "weight_decay": 0.0},
                    ],
                    lr=args.lr,
                    betas=BETAS,
                    fused=True,
                ),
                args.lr,
            )
        ]

    out = args.salida
    if main_rank:
        out.mkdir(parents=True, exist_ok=True)
    start, elapsed, resume, resume_prev = 0, 0.0, out / "resume.pt", out / "resume.prev.pt"
    for cand in (resume, resume_prev):
        if not cand.exists():
            continue
        try:
            state = torch.load(cand, map_location="cpu", weights_only=False)
            assert state["total"] == total, (
                "el resume.pt es de otra ejecución; usa otra carpeta"
            )
            net.load_state_dict(state["model"])
            saved_opts = state["opt"] if isinstance(state["opt"], list) else [state["opt"]]
            for (opt_i, _), sd_i in zip(opts, saved_opts):
                opt_i.load_state_dict(sd_i)
            start, elapsed = state["step"], state["elapsed"]
            if "torch_rng" in state:
                torch.set_rng_state(state["torch_rng"].cpu())
            if torch.cuda.is_available() and state.get("cuda_rng"):
                torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])
            print(f"[reanudar] retomado desde {cand.name} paso={start}", flush=True)
            break
        except Exception as exc:
            print(f"[AVISO] fallo al cargar {cand.name}: {exc}", flush=True)

    def _save_resume_rot(cur_done):
        tmp = out / "resume.tmp.pt"
        torch.save(
            {
                "model": net.state_dict(),
                "opt": [opt_i.state_dict() for opt_i, _ in opts],
                "step": cur_done,
                "total": total,
                "elapsed": elapsed + time.time() - t0,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
            tmp,
        )
        if resume.exists():
            os.replace(resume, resume_prev)
        os.replace(tmp, resume)

    cuts = {round(total * f): round(f * 100) for f in CHECKPOINTS}
    t0 = mark = last_resume_t = time.time()
    window, steps_in_window = torch.zeros((), device="cuda"), 0

    with open(
        out / "log.jsonl" if main_rank else os.devnull, "a", encoding="utf-8"
    ) as log:
        for step in range(start, total):
            batch = torch.from_numpy(
                rows[step * BATCH : (step + 1) * BATCH].astype(np.int64)
            )
            for opt_i, base_lr in opts:
                for g in opt_i.param_groups:
                    g["lr"] = lr_at(step, total, base_lr)
                opt_i.zero_grad(set_to_none=True)
            chunks = batch[local::world].split(args.microbatch)
            for i, chunk in enumerate(chunks):
                chunk = chunk.cuda(non_blocking=True)
                sync = (
                    ddp.no_sync()
                    if ddp is not None and i < len(chunks) - 1
                    else contextlib.nullcontext()
                )
                with sync:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = forward(chunk[:, :-1])
                        loss = F.cross_entropy(
                            logits.float().flatten(0, 1), chunk[:, 1:].flatten()
                        )
                    (loss * len(chunk) / len(batch) * world).backward()
                window += loss.detach() * len(chunk) / len(batch)
            torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
            for opt_i, _ in opts:
                opt_i.step()

            done, steps_in_window = step + 1, steps_in_window + 1
            if done % 25 == 0 or done == total:
                mean = window.clone()
                if world > 1:
                    dist.all_reduce(mean)
                mean = mean.item() / steps_in_window
                if not math.isfinite(mean):
                    raise RuntimeError(f"pérdida no finita en el paso {done}")
                tps = steps_in_window * BATCH * CTX / (time.time() - mark)
                line = {
                    "paso": done,
                    "tokens": done * BATCH * CTX,
                    "perdida": round(mean, 4),
                    "lr": lr_at(step, total, opts[0][1]),
                    "tokens_por_s": round(tps),
                }
                if main_rank:
                    print(json.dumps(line), file=log, flush=True)
                    print(line, flush=True)
                window, steps_in_window, mark = (
                    torch.zeros((), device="cuda"),
                    0,
                    time.time(),
                )
            if done in cuts and main_rank:
                save_hf(net, out / f"ck_{cuts[done]:03d}", tok_path)
                _save_resume_rot(done)
                last_resume_t = time.time()
                print("checkpoint", done * BATCH * CTX, flush=True)
            elif main_rank and done < total and (time.time() - last_resume_t) >= 900:
                _save_resume_rot(done)
                last_resume_t = time.time()
                print(f"[resume] guardado periódico paso={done}", flush=True)

    if main_rank:
        seconds = elapsed + time.time() - t0
        tokens = total * BATCH * CTX
        variant_tags = []
        if args.truncate_bptt:
            variant_tags.append("tbptt")
        if args.input_injection:
            variant_tags.append("inj")
        if args.grt_gate:
            variant_tags.append("grt")
        tag_suffix = ("_" + "_".join(variant_tags)) if variant_tags else ""
        summary = {
            "etapa": args.etapa,
            "parcial": args.pasos is not None,
            "semilla": args.seed,
            "optimizador": args.opt,
            "arquitectura": f"loop_{args.loop_order}_{args.prelude}+{args.core}x{args.loops}+{args.coda}_r{args.lora_rank}{tag_suffix}",
            "truncate_bptt": args.truncate_bptt,
            "input_injection": args.input_injection,
            "grt_gate": args.grt_gate,
            "grt_noise_std": args.grt_noise_std if args.grt_gate else 0.0,
            "capas_efectivas": net.effective_layers,
            "parametros_totales": unique_p,
            "parametros_ejecutados": exec_p,
            "tokens": tokens,
            "flops_6nd_ejecutados": 6 * exec_p * tokens,
            "gpus": world,
            "gpu": torch.cuda.get_device_name(),
            "segundos": round(seconds),
            "horas_gpu": round(seconds * world / 3600, 2),
            "tokens_por_s": round(tokens / max(seconds, 1e-6)),
            "vram_max_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "dataset": DATASET,
            "revision": REVISION,
            "torch": torch.__version__,
        }
        (out / "resumen.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(summary, flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
