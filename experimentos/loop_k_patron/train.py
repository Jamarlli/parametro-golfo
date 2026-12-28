#!/usr/bin/env python3
"""Entrena el baseline con bloques en bucle: 12 capas efectivas con 12/k bloques distintos.

Desde la raíz del repositorio:
  python experimentos/loop_k_patron/train.py --loops 3 --patron ciclo
  torchrun --nproc_per_node=4 experimentos/loop_k_patron/train.py --loops 2 --patron capa

Datos, orden, hiperparámetros y checkpoints son los de baseline/train.py. Cada checkpoint se guarda como un
GPT-NeoX estándar de 12 capas (los bloques repetidos se copian en el orden de ejecución), así que lm-eval lo
evalúa sin código propio.
"""
import argparse
import contextlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, PreTrainedTokenizerFast

from model import LoopedGPT, n_executed_params, n_params

ROOT = Path(__file__).resolve().parents[2]
DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
STAGES = {"minigolfo": {"tokens": 500_000_000, "ficheros": 1}, "golfo": {"tokens": 2_000_000_000, "ficheros": 4}}
MODEL = {"effective_layers": 12, "width": 768, "heads": 12, "mlp": 3072}
VOCAB, CTX, BATCH, SEED = 16384, 1000, 128, 101
LR, BETAS, WEIGHT_DECAY, CLIP, WARMUP, FLOOR = 6e-4, (0.9, 0.95), 0.1, 1.0, 0.02, 0.1
CHECKPOINTS = (0.10, 0.25, 0.50, 0.75, 1.00)


def load_rows(stage):
    """Bloques de 1.001 tokens en el orden de entrenamiento."""
    import pyarrow.parquet as pq

    parts = []
    for i in range(STAGES[stage]["ficheros"]):
        path = hf_hub_download(DATASET, f"data/train-{i:05d}-of-00004.parquet", repo_type="dataset", revision=REVISION)
        col = pq.read_table(path, columns=["tokens"]).column("tokens").combine_chunks()
        parts.append(col.flatten().to_numpy().reshape(-1, CTX + 1))
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def lr_at(step, total):
    warm = max(int(total * WARMUP), 1)
    if step < warm:
        return LR * (step + 1) / warm
    t = (step - warm) / max(total - warm - 1, 1)
    return LR * (FLOOR + (1 - FLOOR) * 0.5 * (1 + math.cos(math.pi * min(t, 1))))


def save_hf(net, out):
    """Exporta a GPT-NeoX de Hugging Face, desenrollando los bloques según net.execution_order()."""
    order, width, heads = net.execution_order(), net.width, net.heads
    cfg = GPTNeoXConfig(
        vocab_size=net.emb.num_embeddings, hidden_size=width, num_hidden_layers=len(order),
        num_attention_heads=heads, intermediate_size=net.mlp, hidden_act="gelu",
        max_position_embeddings=net.context, use_parallel_residual=False, tie_word_embeddings=True,
        rope_theta=10000.0, rotary_pct=1.0, attention_bias=True, layer_norm_eps=1e-5, attention_dropout=0.0,
        hidden_dropout=0.0, bos_token_id=0, eos_token_id=1)
    sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    new = {"gpt_neox.embed_in.weight": sd["emb.weight"], "gpt_neox.final_layer_norm.weight": sd["ln.weight"],
           "gpt_neox.final_layer_norm.bias": sd["ln.bias"]}
    for i, j in enumerate(order):
        a, b = f"blocks.{j}.", f"gpt_neox.layers.{i}."
        for src, dst in [("ln1", "input_layernorm"), ("ln2", "post_attention_layernorm"), ("proj", "attention.dense"),
                         ("up", "mlp.dense_h_to_4h"), ("down", "mlp.dense_4h_to_h")]:
            for p in ("weight", "bias"):
                new[f"{b}{dst}.{p}"] = sd[f"{a}{src}.{p}"]
        for p in ("weight", "bias"):  # aquí el orden es [q|k|v] y GPT-NeoX lo quiere por cabeza
            t = sd[f"{a}qkv.{p}"]
            t = t.reshape(3, heads, width // heads, *t.shape[1:]).transpose(0, 1).reshape(t.shape)
            new[f"{b}attention.query_key_value.{p}"] = t.contiguous()
    hf = GPTNeoXForCausalLM(cfg)
    missing, unexpected = hf.load_state_dict(new, strict=False)
    hf.tie_weights()
    assert not unexpected and set(missing) <= {"embed_out.weight", "lm_head.weight"}, (missing, unexpected)
    hf.save_pretrained(out)
    tok = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
    PreTrainedTokenizerFast(tokenizer_file=str(tok), bos_token="<bos>", eos_token="<eos>",
                            clean_up_tokenization_spaces=False).save_pretrained(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loops", type=int, choices=[1, 2, 3, 4], required=True)
    ap.add_argument("--patron", choices=["ciclo", "capa"], required=True)
    ap.add_argument("--semilla", type=int, default=SEED)
    ap.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16", help="fp16 (con GradScaler) para T4 y similares")
    ap.add_argument("--etapa", choices=list(STAGES), default="minigolfo")
    ap.add_argument("--salida", type=Path, help="por defecto resultados/loop_k_patron/k<loops>_<patron>")
    ap.add_argument("--microbatch", type=int, default=16, help="bájalo si falta memoria de GPU")
    ap.add_argument("--pasos", type=int, help="prueba corta con este número de pasos")
    ap.add_argument("--solo-checkpoint-final", action="store_true", help="guarda solo el checkpoint del 100 %%")
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()

    world, local = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl")
    main_rank = local == 0
    total = args.pasos or STAGES[args.etapa]["tokens"] // (BATCH * CTX)
    rows = load_rows(args.etapa)
    assert len(rows) >= total * BATCH

    torch.manual_seed(args.semilla)
    torch.set_float32_matmul_precision("high")
    net = LoopedGPT(VOCAB, loops=args.loops, pattern=args.patron, context=CTX, **MODEL).cuda()
    ddp = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local]) if world > 1 else None
    forward = ddp or net
    if not args.no_compile:
        forward = torch.compile(forward)
    decay = [p for p in net.parameters() if p.dim() >= 2]
    rest = [p for p in net.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": rest, "weight_decay": 0.0}],
                            lr=LR, betas=BETAS, fused=True)
    amp_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=args.dtype == "fp16")

    run = f"k{args.loops}_{args.patron}"
    out = args.salida or ROOT / "resultados" / "loop_k_patron" / run
    if main_rank:
        out.mkdir(parents=True, exist_ok=True)
    start, elapsed, resume = 0, 0.0, out / "resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        assert state["total"] == total, "el resume.pt es de otra ejecución; usa otra carpeta"
        assert state.get("run") == run, f"el resume.pt es de {state.get('run')}, no de {run}; usa otra carpeta"
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        if "scaler" in state:
            scaler.load_state_dict(state["scaler"])
        start, elapsed = state["step"], state["elapsed"]
    fractions = (1.00,) if args.solo_checkpoint_final else CHECKPOINTS
    cuts = {round(total * f): round(f * 100) for f in fractions}
    log = open(out / "log.jsonl" if main_rank else os.devnull, "a")
    t0 = mark = time.time()
    window, steps_in_window = torch.zeros((), device="cuda"), 0

    for step in range(start, total):
        batch = torch.from_numpy(rows[step * BATCH : (step + 1) * BATCH].astype(np.int64))
        for g in opt.param_groups:
            g["lr"] = lr_at(step, total)
        opt.zero_grad(set_to_none=True)
        chunks = batch[local::world].split(args.microbatch)
        for i, chunk in enumerate(chunks):
            chunk = chunk.cuda(non_blocking=True)
            sync = ddp.no_sync() if ddp is not None and i < len(chunks) - 1 else contextlib.nullcontext()
            with sync:
                with torch.autocast("cuda", dtype=amp_dtype):
                    logits = forward(chunk[:, :-1])
                    loss = F.cross_entropy(logits.float().flatten(0, 1), chunk[:, 1:].flatten())
                scaler.scale(loss * len(chunk) / len(batch) * world).backward()
            window += loss.detach() * len(chunk) / len(batch)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
        scaler.step(opt)
        scaler.update()

        done, steps_in_window = step + 1, steps_in_window + 1
        if done % 25 == 0 or done == total:
            mean = window.clone()
            if world > 1:
                dist.all_reduce(mean)
            mean = mean.item() / steps_in_window
            if not math.isfinite(mean):
                raise RuntimeError(f"pérdida no finita en el paso {done}")
            tps = steps_in_window * BATCH * CTX / (time.time() - mark)
            line = {"paso": done, "tokens": done * BATCH * CTX, "perdida": round(mean, 4),
                    "lr": lr_at(step, total), "tokens_por_s": round(tps)}
            if main_rank:
                print(json.dumps(line), file=log, flush=True)
                print(line, flush=True)
            window, steps_in_window, mark = torch.zeros((), device="cuda"), 0, time.time()
        if done in cuts and main_rank:
            save_hf(net, out / f"ck_{cuts[done]:03d}")
            torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                        "step": done, "total": total, "run": run, "elapsed": elapsed + time.time() - t0}, resume)
            print("checkpoint", done * BATCH * CTX, flush=True)

    if main_rank:
        seconds = elapsed + time.time() - t0
        tokens, executed = total * BATCH * CTX, n_executed_params(net)
        summary = {
            "etapa": args.etapa, "parcial": args.pasos is not None, "semilla": args.semilla,
            "loops": args.loops, "patron": args.patron, "orden_bloques": net.execution_order(),
            "capas_unicas": len(net.blocks), "capas_efectivas": net.effective_layers,
            "parametros_unicos": n_params(net), "parametros_ejecutados": executed, "tokens": tokens,
            "flops_6nd_ejecutados": 6 * executed * tokens, "dtype": args.dtype, "compilado": not args.no_compile,
            "microbatch": args.microbatch, "gpus": world, "gpu": torch.cuda.get_device_name(),
            "segundos": round(seconds), "horas_gpu": round(seconds * world / 3600, 2),
            "tokens_por_s": round(tokens / seconds), "vram_max_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "dataset": DATASET, "revision": REVISION, "torch": torch.__version__,
        }
        (out / "resumen.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(summary, flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
