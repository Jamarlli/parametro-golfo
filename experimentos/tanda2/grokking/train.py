#!/usr/bin/env python3
"""Entrena el GPT denso del baseline (97,6M params) con dos experimentos de grokking (tanda 2):

- G1 (Don't Drop Dropout, arXiv:2609.05275):
    python experimentos/tanda2/grokking/train.py --layer-drop-max 0.20 --layer-drop-end 0.80 --microbatch 32 --no-compile
- G2 (Output Embedding Centering, arXiv:2601.02031):
    python experimentos/tanda2/grokking/train.py --oec-center --lr 9e-4 --microbatch 32 --no-compile

Exporta cada checkpoint a GPTNeoXForCausalLM estándar evaluable directamente con lm-eval.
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

from model import (
    GrokkingGPT,
    layer_drop_prob_at,
    n_block_params,
    n_executed_params,
    n_fixed_params,
    n_params,
    step_flops,
)

ROOT = Path(__file__).resolve().parents[3]
DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
STAGES = {"minigolfo": {"tokens": 500_000_000, "ficheros": 1}, "golfo": {"tokens": 2_000_000_000, "ficheros": 4}}
MODEL = {"layers": 12, "width": 768, "heads": 12, "mlp": 3072}
VOCAB, CTX, BATCH, SEED = 16384, 1000, 128, 101
DEFAULT_LR, BETAS, WEIGHT_DECAY, CLIP, WARMUP, FLOOR = 6e-4, (0.9, 0.95), 0.1, 1.0, 0.02, 0.1
CHECKPOINTS = (0.10, 0.25, 0.50, 0.75, 1.00)
BASELINE_MINIGOLFO_FLOPS = 292_897_989_328_896_000


def load_rows(stage, extra_files=0):
    """Bloques de 1.001 tokens en el orden de entrenamiento."""
    import pyarrow.parquet as pq

    n_files = min(STAGES[stage]["ficheros"] + extra_files, 4)
    parts = []
    for i in range(n_files):
        path = hf_hub_download(DATASET, f"data/train-{i:05d}-of-00004.parquet", repo_type="dataset", revision=REVISION)
        col = pq.read_table(path, columns=["tokens"]).column("tokens").combine_chunks()
        arr = col.flatten().to_numpy().reshape(-1, CTX + 1).astype(np.int32, copy=False)
        parts.append(arr)
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def lr_at_step(step, total, lr):
    warm = max(int(total * WARMUP), 1)
    if step < warm:
        return lr * (step + 1) / warm
    t = (step - warm) / max(total - warm - 1, 1)
    return lr * (FLOOR + (1 - FLOOR) * 0.5 * (1 + math.cos(math.pi * min(t, 1))))


def lr_at_flops(flops_done, budget_flops, full_step_flops, lr):
    """Schedule de LR indexado por presupuesto de FLOPs (warmup 2 % + cosine decay a 10 %)."""
    warm_flops = max(budget_flops * WARMUP, full_step_flops)
    if flops_done < warm_flops:
        return lr * min((flops_done + full_step_flops) / warm_flops, 1.0)
    t = (flops_done - warm_flops) / max(budget_flops - warm_flops, 1.0)
    return lr * (FLOOR + (1 - FLOOR) * 0.5 * (1 + math.cos(math.pi * min(max(t, 0.0), 1.0))))


def save_hf(net, out):
    """Exporta el modelo completo de 12 capas a GPT-NeoX de Hugging Face.

    Si net.oec_center está activo, guarda tie_word_embeddings=False con embed_out.weight
    ya centrado para que lm-eval reproduzca exactamente los mismos logits sin código propio.
    """
    n_layers, width, heads = len(net.blocks), net.width, net.heads
    cfg = GPTNeoXConfig(
        vocab_size=net.emb.num_embeddings, hidden_size=width, num_hidden_layers=n_layers,
        num_attention_heads=heads, intermediate_size=net.mlp, hidden_act="gelu",
        max_position_embeddings=net.context, use_parallel_residual=False,
        tie_word_embeddings=not net.oec_center,
        rope_theta=10000.0, rotary_pct=1.0, attention_bias=True, layer_norm_eps=1e-5, attention_dropout=0.0,
        hidden_dropout=0.0, bos_token_id=0, eos_token_id=1)
    sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    emb_w = sd["emb.weight"]
    new = {
        "gpt_neox.embed_in.weight": emb_w,
        "gpt_neox.final_layer_norm.weight": sd["ln.weight"],
        "gpt_neox.final_layer_norm.bias": sd["ln.bias"],
    }
    if net.oec_center:
        new["embed_out.weight"] = (emb_w - emb_w.mean(dim=0, keepdim=True)).contiguous()
    for i in range(n_layers):
        a, b = f"blocks.{i}.", f"gpt_neox.layers.{i}."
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
    if net.oec_center:
        assert not unexpected and not missing, (missing, unexpected)
    else:
        hf.tie_weights()
        assert not unexpected and set(missing) <= {"embed_out.weight", "lm_head.weight"}, (missing, unexpected)
    hf.save_pretrained(out)
    tok = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
    PreTrainedTokenizerFast(tokenizer_file=str(tok), bos_token="<bos>", eos_token="<eos>",
                            clean_up_tokenization_spaces=False).save_pretrained(out)


def default_run_name(args):
    parts = []
    if args.layer_drop_max > 0:
        parts.append(f"g1_ld{round(args.layer_drop_max * 100)}_e{round(args.layer_drop_end * 100)}")
    if args.oec_center:
        parts.append("g2_oec")
    if not parts:
        parts.append("baseline")
    if abs(args.lr - DEFAULT_LR) > 1e-12:
        parts.append(f"lr{args.lr:g}")
    return "_".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer-drop-max", type=float, default=0.0,
                    help="G1: probabilidad inicial de saltar cada bloque intermedio 1..L-2 (ej. 0.20)")
    ap.add_argument("--layer-drop-end", type=float, default=0.80,
                    help="G1: fracción del presupuesto de FLOPs donde p_drop llega a 0 (ej. 0.80)")
    ap.add_argument("--oec-center", action="store_true",
                    help="G2: centra w_out = emb.weight - emb.weight.mean(dim=0, keepdim=True)")
    ap.add_argument("--lr", type=float, default=DEFAULT_LR, help="learning rate pico (defecto 6e-4; G2 usa 9e-4)")
    ap.add_argument("--semilla", type=int, default=SEED)
    ap.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16", help="fp16 (con GradScaler) para T4 y similares")
    ap.add_argument("--etapa", choices=list(STAGES), default="minigolfo")
    ap.add_argument("--salida", type=Path, help="carpeta de salida (por defecto resultados/tanda2/grokking/<run>)")
    ap.add_argument("--microbatch", type=int, default=32, help="bájalo si falta memoria de GPU")
    ap.add_argument("--pasos", type=int, help="prueba corta equivalente a este número de pasos del baseline")
    ap.add_argument("--solo-checkpoint-final", action="store_true", help="guarda solo el checkpoint del 100 %%")
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()

    if not 0.0 <= args.layer_drop_max < 1.0:
        raise ValueError(f"--layer-drop-max debe estar en [0, 1), no {args.layer_drop_max}")
    if args.layer_drop_max > 0 and not 0.0 < args.layer_drop_end <= 1.0:
        raise ValueError(f"--layer-drop-end debe estar en (0, 1], no {args.layer_drop_end}")

    world, local = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl")
    main_rank = local == 0

    baseline_steps = args.pasos or STAGES[args.etapa]["tokens"] // (BATCH * CTX)
    extra_files = 1 if args.layer_drop_max > 0 else 0
    rows = load_rows(args.etapa, extra_files=extra_files)

    torch.manual_seed(args.semilla)
    torch.set_float32_matmul_precision("high")
    net = GrokkingGPT(VOCAB, context=CTX, oec_center=args.oec_center, **MODEL).cuda()
    total_params = n_params(net)
    full_step_flops = step_flops(net, len(net.blocks), BATCH, CTX)
    budget_flops = full_step_flops * baseline_steps
    if args.etapa == "minigolfo" and args.pasos is None:
        assert budget_flops == BASELINE_MINIGOLFO_FLOPS, (budget_flops, BASELINE_MINIGOLFO_FLOPS)

    ddp = (torch.nn.parallel.DistributedDataParallel(
        net, device_ids=[local], find_unused_parameters=(args.layer_drop_max > 0))
           if world > 1 else None)
    forward = ddp or net
    if not args.no_compile:
        forward = torch.compile(forward)

    decay = [p for p in net.parameters() if p.dim() >= 2]
    rest = [p for p in net.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": rest, "weight_decay": 0.0}],
                            lr=args.lr, betas=BETAS, fused=True)
    amp_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=args.dtype == "fp16")

    run = default_run_name(args)
    out = args.salida or ROOT / "resultados" / "tanda2" / "grokking" / run
    if main_rank:
        out.mkdir(parents=True, exist_ok=True)

    step, elapsed, flops_ejecutados = 0, 0.0, 0
    saved_cuts = set()
    blocks_executed_total, blocks_dropped_total = 0, 0
    resume = out / "resume.pt"
    resume_prev = out / "resume.prev.pt"
    for cand in (resume, resume_prev):
        if not cand.exists():
            continue
        try:
            state = torch.load(cand, map_location="cpu", weights_only=False)
            assert state["budget_flops"] == budget_flops, "el resume.pt es de otro presupuesto; usa otra carpeta"
            assert state.get("run") == run, f"el resume.pt es de {state.get('run')}, no de {run}; usa otra carpeta"
            net.load_state_dict(state["model"])
            opt.load_state_dict(state["opt"])
            if "scaler" in state:
                scaler.load_state_dict(state["scaler"])
            step = state["step"]
            elapsed = state["elapsed"]
            flops_ejecutados = state["flops_ejecutados"]
            saved_cuts = set(state.get("saved_cuts", []))
            blocks_executed_total = state.get("blocks_executed_total", 0)
            blocks_dropped_total = state.get("blocks_dropped_total", 0)
            if "torch_rng" in state:
                torch.set_rng_state(state["torch_rng"].cpu())
            if torch.cuda.is_available() and state.get("cuda_rng"):
                torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])
            print(f"[reanudar] retomado desde {cand.name} paso={step}", flush=True)
            break
        except Exception as exc:
            print(f"[AVISO] fallo al cargar {cand.name}: {exc}", flush=True)

    def _save_resume_rot():
        tmp = out / "resume.tmp.pt"
        torch.save({
            "model": net.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
            "step": step, "flops_ejecutados": flops_ejecutados, "budget_flops": budget_flops,
            "saved_cuts": sorted(saved_cuts), "blocks_executed_total": blocks_executed_total,
            "blocks_dropped_total": blocks_dropped_total, "run": run, "elapsed": elapsed + time.time() - t0,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }, tmp)
        if resume.exists():
            os.replace(resume, resume_prev)
        os.replace(tmp, resume)

    fractions = (1.00,) if args.solo_checkpoint_final else CHECKPOINTS
    cut_targets = [(round(f * 100), int(round(budget_flops * f))) for f in fractions]

    log = open(out / "log.jsonl" if main_rank else os.devnull, "a")
    t0 = mark = last_resume_t = time.time()
    window = torch.zeros((), device="cuda")
    steps_in_window, blocks_in_window = 0, 0
    drop_gen = torch.Generator(device="cpu")

    net.train()
    while flops_ejecutados < budget_flops:
        if (step + 1) * BATCH > len(rows):
            raise RuntimeError(f"Se agotaron las filas del dataset en el paso {step} ({len(rows)} filas cargadas)")
        batch = torch.from_numpy(rows[step * BATCH : (step + 1) * BATCH].astype(np.int64))

        p_drop = layer_drop_prob_at(flops_ejecutados, budget_flops, args.layer_drop_max, args.layer_drop_end)
        if p_drop > 0.0:
            drop_gen.manual_seed(args.semilla * 1_000_003 + step)
            active_blocks = net.sample_active_blocks(drop_prob=p_drop, generator=drop_gen)
        else:
            active_blocks = tuple(range(len(net.blocks)))

        if args.layer_drop_max > 0.0:
            cur_lr = lr_at_flops(flops_ejecutados, budget_flops, full_step_flops, args.lr)
        else:
            cur_lr = lr_at_step(step, baseline_steps, args.lr)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        chunks = batch[local::world].split(args.microbatch)
        for i, chunk in enumerate(chunks):
            chunk = chunk.cuda(non_blocking=True)
            sync = ddp.no_sync() if ddp is not None and i < len(chunks) - 1 else contextlib.nullcontext()
            with sync:
                with torch.autocast("cuda", dtype=amp_dtype):
                    logits = forward(chunk[:, :-1], active_blocks=active_blocks)
                    loss = F.cross_entropy(logits.float().flatten(0, 1), chunk[:, 1:].flatten())
                scaler.scale(loss * len(chunk) / len(batch) * world).backward()
            window += loss.detach() * len(chunk) / len(batch)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
        scaler.step(opt)
        scaler.update()

        n_active = len(active_blocks)
        flops_step = step_flops(net, n_active, BATCH, CTX)
        flops_ejecutados += flops_step
        blocks_executed_total += n_active
        blocks_dropped_total += len(net.blocks) - n_active
        step += 1
        steps_in_window += 1
        blocks_in_window += n_active
        finished = flops_ejecutados >= budget_flops

        if step % 25 == 0 or finished:
            mean = window.clone()
            if world > 1:
                dist.all_reduce(mean)
            mean = mean.item() / steps_in_window
            if not math.isfinite(mean):
                raise RuntimeError(f"pérdida no finita en el paso {step}")
            tps = steps_in_window * BATCH * CTX / max(time.time() - mark, 1e-6)
            line = {
                "paso": step,
                "tokens": step * BATCH * CTX,
                "flops_ejecutados": flops_ejecutados,
                "progreso_flops": round(flops_ejecutados / budget_flops, 4),
                "capas_activas_media": round(blocks_in_window / steps_in_window, 2),
                "p_drop": round(p_drop, 4),
                "perdida": round(mean, 4),
                "lr": cur_lr,
                "tokens_por_s": round(tps),
            }
            if main_rank:
                print(json.dumps(line), file=log, flush=True)
                print(line, flush=True)
            window, steps_in_window, blocks_in_window, mark = torch.zeros((), device="cuda"), 0, 0, time.time()

        if main_rank:
            to_save = [pct for pct, target in cut_targets
                       if pct not in saved_cuts and (flops_ejecutados >= target or (finished and pct == 100))]
            for pct in to_save:
                save_hf(net, out / f"ck_{pct:03d}")
                saved_cuts.add(pct)
                _save_resume_rot()
                last_resume_t = time.time()
                print(f"checkpoint ck_{pct:03d} tokens={step * BATCH * CTX} flops={flops_ejecutados}", flush=True)
            if not finished and (time.time() - last_resume_t) >= 900:
                _save_resume_rot()
                last_resume_t = time.time()
                print(f"[resume] guardado periódico paso={step}", flush=True)

    if main_rank:
        seconds = elapsed + time.time() - t0
        tokens = step * BATCH * CTX
        summary = {
            "etapa": args.etapa, "parcial": args.pasos is not None, "semilla": args.semilla,
            "run": run, "lr": args.lr,
            "layer_drop_max": args.layer_drop_max, "layer_drop_end": args.layer_drop_end,
            "oec_center": args.oec_center,
            "parametros": total_params,
            "parametros_fijos": n_fixed_params(net),
            "parametros_por_bloque": n_block_params(net),
            "pasos": step, "tokens": tokens,
            "flops_presupuesto": budget_flops,
            "flops_6nd_ejecutados": flops_ejecutados,
            "capas_activas_media": round(blocks_executed_total / max(step, 1), 3),
            "bloques_saltados_total": blocks_dropped_total,
            "dtype": args.dtype, "compilado": not args.no_compile,
            "microbatch": args.microbatch, "gpus": world, "gpu": torch.cuda.get_device_name(),
            "segundos": round(seconds), "horas_gpu": round(seconds * world / 3600, 2),
            "tokens_por_s": round(tokens / max(seconds, 1e-6)),
            "vram_max_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "dataset": DATASET, "revision": REVISION, "torch": torch.__version__,
        }
        (out / "resumen.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(summary, flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
