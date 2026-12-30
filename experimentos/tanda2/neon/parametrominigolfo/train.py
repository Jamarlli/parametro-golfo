"""Entrenamiento de MiniGolfo en una GPU. Ejecutar python -m parametrominigolfo.train."""

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from torch.nn import functional as F
from transformers import PreTrainedTokenizerFast

from dory2.modeling_dory2 import _fla_chunk_gated_delta_product

from .budget import BATCH, BUDGET, NS_STEPS, ROWS, cost, muon_cost, muon_parameter, plan
from .modeling_doryneon import DoryNeonConfig, DoryNeonForCausalLM

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = next(
    (p for p in (ROOT, *ROOT.parents) if (p / "tokenizer/spanislm-16k-baseline/tokenizer.json").exists()),
    ROOT,
)
DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
FILE = "data/train-00000-of-00004.parquet"
SHA256 = "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766"
TOKENIZER = REPO_ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
MODEL_FILES = (
    "dory2/configuration_dory2.py",
    "dory2/modeling_dory2.py",
    "parametrominigolfo/modeling_doryneon.py",
)
SOURCES = (*MODEL_FILES, "parametrominigolfo/train.py", "parametrominigolfo/budget.py")
LR = {"muon": 0.016, "embed": 0.006, "head": 0.002, "experts": 0.0015, "rest": 0.001}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _load_shard(index):
    rel = f"data/train-{index:05d}-of-00004.parquet"
    path = None
    for base in (ROOT, REPO_ROOT):
        cand = base / "datos" / Path(rel).name
        if cand.exists():
            path = cand
            break
    if path is None:
        path = Path(hf_hub_download(DATASET, rel, repo_type="dataset", revision=REVISION, token=False))
    if index == 0 and digest(path) != SHA256:
        raise ValueError("El parquet no corresponde a la revisión oficial")
    data = pq.read_table(path, columns=["tokens"]).column(0).combine_chunks()
    if len(data) != ROWS or data.null_count or not np.all(data.value_lengths().to_numpy() == 1001):
        raise ValueError("Se esperaban 500.000 bloques de 1.001 tokens")
    return data.flatten().to_numpy().reshape(ROWS, 1001)


def load_rows(needed_rows=ROWS):
    n_shards = max(1, math.ceil(needed_rows / ROWS))
    if n_shards > 4:
        raise ValueError(f"Se piden {needed_rows} filas (> 4 shards disponibles)")
    parts = [_load_shard(i) for i in range(n_shards)]
    return np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]


def optimizers(net):
    # La partición no cambia al activar los bucles. Sin gradiente, AdamW omite esos parámetros.
    parts = {name: [] for name in LR}
    for name, p in net.named_parameters():
        if muon_parameter(name, p):
            group = "muon"
        elif name == "embed.weight":
            group = "embed"
        elif name == "lm_head.weight":
            group = "head"
        elif name.endswith((".op.up", ".op.down")):
            group = "experts"
        else:
            group = "rest"
        parts[group].append(p)
    muon = torch.optim.Muon(
        parts.pop("muon"), lr=LR["muon"], momentum=0.95, weight_decay=0.01, ns_steps=NS_STEPS
    )
    muon.param_groups[0]["peak"] = LR["muon"]
    adam = torch.optim.AdamW(
        [
            {"params": params, "lr": LR[name], "peak": LR[name], "weight_decay": 0 if name == "rest" else 0.1}
            for name, params in parts.items()
            if params
        ],
        betas=(0.9, 0.95),
        fused=net.embed.weight.is_cuda,
    )
    return muon, adam


def schedule(frac):
    if frac < 0.03:
        return frac / 0.03
    if frac < 0.70:
        return 1.0
    return 0.05 + 0.95 * (1 - math.sqrt(min(1.0, (frac - 0.70) / 0.30)))


def save_model(net, path, mixed):
    """Guardar un modelo autocontenido, incluido el código para AutoModelForCausalLM."""
    tmp = path.with_name("." + path.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    original = net.config
    net.config = deepcopy(original)
    try:
        net.config.n_recurrent_loops = original.n_recurrent_loops if mixed else 1
        net.config.use_loop_conditioning = mixed
        net.config.auto_map = {
            "AutoConfig": "modeling_doryneon.DoryNeonConfig",
            "AutoModelForCausalLM": "modeling_doryneon.DoryNeonForCausalLM",
        }
        net.save_pretrained(tmp, safe_serialization=True)
    finally:
        net.config = original
    for filename in MODEL_FILES:
        shutil.copy2(ROOT / filename, tmp)
    PreTrainedTokenizerFast(
        tokenizer_file=str(TOKENIZER),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    ).save_pretrained(tmp)
    shutil.copyfile(TOKENIZER, tmp / "tokenizer.json")
    if path.exists():
        # Si se interrumpió entre el guardado de pesos y el del optimizador,
        # conservar la salida incompleta fuera del nombre oficial del corte.
        path.rename(path.with_name(f".anterior-{path.name}-{time.time_ns()}"))
    tmp.rename(path)


def save_state(path, net, opts, signature, step, elapsed):
    tmp = path.with_suffix(".tmp")
    prev = path.with_name(path.stem + ".prev" + path.suffix)
    torch.save(
        {
            "model": net.state_dict(),
            "opts": [opt.state_dict() for opt in opts],
            "signature": signature,
            "step": step,
            "elapsed": elapsed,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        tmp,
    )
    if path.exists():
        path.replace(prev)
    tmp.replace(path)


def restore(path, net, opts, signature):
    prev = path.with_name(path.stem + ".prev" + path.suffix)
    last_exc = None
    for cand in (path, prev):
        if not cand.exists():
            continue
        try:
            state = torch.load(cand, weights_only=False, map_location="cpu")
            if state["signature"] != signature:
                raise ValueError("La configuración, los datos o el código han cambiado desde el guardado")
            net.load_state_dict(state["model"])
            for opt, saved in zip(opts, state["opts"], strict=True):
                opt.load_state_dict(saved)
            if "torch_rng" in state:
                torch.set_rng_state(state["torch_rng"].cpu())
            if torch.cuda.is_available() and state.get("cuda_rng"):
                torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])
            print(f"[reanudar] retomado desde {cand.name} paso={state['step']}", flush=True)
            return state["step"], state["elapsed"]
        except Exception as exc:
            last_exc = exc
            print(f"[AVISO] fallo al cargar {cand.name}: {exc}", flush=True)
    raise last_exc


def train_batch(net, opts, batch, step, progress, criterion):
    net.zero_grad(set_to_none=True)
    for opt in opts:
        for group in opt.param_groups:
            group["lr"] = group["peak"] * schedule(progress)
    start = 0
    stats = torch.zeros(2, device=batch.device)
    for size, k in step.chunks:
        x = batch[start : start + size]
        start += size
        with torch.autocast(batch.device.type, dtype=torch.bfloat16, enabled=batch.is_cuda):
            hidden, aux = net.hidden(x[:, :-1], k, step.mixed)
            ce = criterion(hidden, x[:, 1:])
            loss = ce + net.config.aux_coef * aux
        (loss * (size / len(batch))).backward()
        stats += torch.stack((ce.detach(), aux.detach())) * (size / len(batch))
    if start != len(batch):
        raise ValueError("El plan no cubre el lote")
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    for opt in opts:
        opt.step()
    return stats, norm


def args_cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--semilla", type=int, default=101)
    p.add_argument("--salida", type=Path)
    p.add_argument("--microbatch", type=int, default=32)
    p.add_argument("--microbatch-loop", type=int, default=28)
    p.add_argument("--switch", type=float, default=0.60)
    p.add_argument("--sin-loop", action="store_true", help="Desactivar fase elástica (100% presupuesto en k=1 fijo)")
    p.add_argument("--sin-attnres", action="store_true", help="Sustituir AttnRes (BlockReadout) por suma residual")
    p.add_argument("--pasos", type=int, help="Prueba corta sin checkpoints oficiales")
    p.add_argument("--plan", action="store_true", help="Calcular el presupuesto sin descargar datos")
    p.add_argument("--compile", action="store_true", help="Compilar la entropía cruzada y las capas densas")
    p.add_argument("--no-compile", action="store_true", help="Desactivar torch.compile explícitamente (Windows)")
    p.add_argument(
        "--permitir-sin-fla",
        action="store_true",
        help="Permitir fallback PyTorch puro si fla-core no está instalado (más lento)",
    )
    p.add_argument("--eval-dir", type=Path, help="Evaluar cada corte en cuanto esté guardado")
    return p.parse_args()


def evaluate(out, name, dest):
    """Una carpeta y un resultado completo por corte. No interviene en la optimización."""
    eval_script = REPO_ROOT / "evals/bpb_heldout/tools/evaluar_ejecucion.py"
    if eval_script.exists():
        cmd = [
            sys.executable,
            "-u",
            str(eval_script),
            str(out.resolve()),
            "--cortes",
            name,
            "--salida",
            str(dest.resolve()),
            "--model-args-extra",
            "dtype=bfloat16,trust_remote_code=True,prefix_token_id=1",
            "--batch-size",
            "16",
            "--log-samples",
        ]
    else:
        ck = (out / name).resolve()
        cmd = [
            sys.executable,
            "-m",
            "lm_eval",
            "--model",
            "hf",
            "--model_args",
            f"pretrained={ck},dtype=bfloat16,trust_remote_code=True,prefix_token_id=1",
            "--tasks",
            "spanislm_bpb_heldout",
            "--include_path",
            str((REPO_ROOT / "evals/bpb_heldout/tasks").resolve()),
            "--batch_size",
            "16",
            "--output_path",
            str((dest / name).resolve()),
        ]
    subprocess.run(cmd, check=True, cwd=REPO_ROOT)


def main():
    args = args_cli()
    use_compile = args.compile and not args.no_compile
    switch = 1.0 if args.sin_loop else args.switch
    torch.manual_seed(args.semilla)
    cfg = DoryNeonConfig(use_attnres=not args.sin_attnres)
    net = DoryNeonForCausalLM(cfg)
    size = BATCH * cfg.max_position_embeddings
    muon = muon_cost(net)
    max_rows = 2 * ROWS if switch >= 1.0 else ROWS
    steps = plan(cfg, muon, args.semilla, args.microbatch, args.microbatch_loop, switch, rows=max_rows)
    if args.pasos is not None and not 1 <= args.pasos < len(steps):
        raise ValueError("--pasos debe ser positivo y menor que la ejecución completa")
    cuts, depths = {}, Counter()
    for i, step in enumerate(steps, 1):
        for n, k in step.chunks:
            depths[k] += n
        if step.checkpoint:
            cuts[f"ck_{step.checkpoint:03d}"] = {
                "paso": i,
                "tokens": i * size,
                "flops": step.flops,
                "flops_6nd": step.flops_6nd,
                "k": cfg.n_recurrent_loops if step.mixed else 1,
            }
    variante = "doryneon"
    if args.sin_loop and args.sin_attnres:
        variante = "doryneon_sin_loop_sin_attnres"
    elif args.sin_loop:
        variante = "doryneon_sin_loop"
    elif args.sin_attnres:
        variante = "doryneon_sin_attnres"
    summary = {
        "etapa": "minigolfo",
        "variante": variante,
        "modelo": "DoryNeon",
        "semilla": args.semilla,
        "parcial": args.pasos is not None,
        "dataset": DATASET,
        "revision": REVISION,
        "sha256_parquet": SHA256,
        "parametros": net.num_parameters(),
        "presupuesto": BUDGET,
        "lote": BATCH,
        "contexto": cfg.max_position_embeddings,
        "pasos": len(steps),
        "tokens": len(steps) * size,
        "flops": steps[-1].flops,
        "flops_6nd": steps[-1].flops_6nd,
        "parametros_activos_media": steps[-1].flops_6nd / (6 * len(steps) * size),
        "filas_por_k": dict(depths),
        "cortes": cuts,
        "muon_flops_paso": muon,
        "lr": LR,
        "switch": switch,
        "sin_loop": args.sin_loop,
        "use_attnres": cfg.use_attnres,
        "microbatch": args.microbatch,
        "microbatch_loop": args.microbatch_loop,
        "compile": use_compile,
        "torch": str(torch.__version__),
        "costes": {
            f"k{k}_cond{int(c)}": cost(cfg, k, c)
            for c in (False, True)
            for k in range(1, cfg.n_recurrent_loops + 1)
            if c or k == 1
        },
        "sha256_codigo": {f: digest(ROOT / f) for f in SOURCES},
    }
    print(json.dumps({"cortes": cuts, "parametros": summary["parametros"]}), flush=True)
    if args.plan:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Entrenamiento completo requiere GPU. Para CPU usar --plan y pytest.")
    if _fla_chunk_gated_delta_product is None:
        if not args.permitir_sin_fla:
            raise RuntimeError(
                "No se pudo importar fla-core. Instálalo o pasa --permitir-sin-fla para usar el fallback PyTorch."
            )
        print("AVISO: fla-core no disponible; usando fallback PyTorch puro (más lento).", flush=True)
    out = args.salida or REPO_ROOT / "resultados" / "parametrominigolfo" / f"s{args.semilla}"
    if args.pasos:
        out = out / f"smoke-{args.pasos}"
    out.mkdir(parents=True, exist_ok=True)
    resume = out / "resume.pt"
    limit = args.pasos or len(steps)
    signature = hashlib.sha256(json.dumps([summary, limit], sort_keys=True).encode()).hexdigest()
    if not resume.exists() and any(out.iterdir()):
        raise FileExistsError(f"Se necesita una carpeta vacía o con resume.pt propio: {out}")
    net.cuda()
    opts = optimizers(net)
    start, elapsed = restore(resume, net, opts, signature) if resume.exists() else (0, 0.0)
    if start == limit and (out / "resumen.json").exists():
        print("Ejecución completa", flush=True)
        return
    rows = load_rows(limit * BATCH)
    torch.set_float32_matmul_precision("high")

    def criterion(hidden, target):
        logits = net.lm_head(hidden)
        return F.cross_entropy(logits.flatten(0, 1), target.reshape(-1))

    if use_compile:
        torch._dynamo.config.cache_size_limit = 64
        for layer in net.layers:
            if layer.kind != "moe":
                layer.compile()
        criterion = torch.compile(criterion)
    (out / "plan.json").write_text(json.dumps(summary, indent=2) + "\n")
    torch.cuda.synchronize()
    begin = mark = last_resume_t = time.monotonic()
    stats = torch.zeros(2, device="cuda")
    last = start
    log_path = out / "log.jsonl"
    if start and log_path.exists():
        valid = []
        for line in log_path.read_text().splitlines():
            if json.loads(line)["paso"] > start:
                break
            valid.append(line + "\n")
        log_path.write_text("".join(valid))
    with log_path.open("a") as log:
        for i in range(start + 1, limit + 1):
            step = steps[i - 1]
            batch = torch.from_numpy(rows[(i - 1) * BATCH : i * BATCH].astype(np.int64)).cuda(
                non_blocking=True
            )
            progress = step.flops / steps[limit - 1].flops
            values, norm = train_batch(net, opts, batch, step, progress, criterion)
            stats += values
            if i in (1, 5, 10) or i % 25 == 0 or i == limit or step.checkpoint:
                ce, aux = (stats / (i - last)).tolist()
                if not math.isfinite(ce + aux):
                    raise FloatingPointError(f"Valor no finito en el paso {i}")
                now = time.monotonic()
                record = {
                    "paso": i,
                    "tokens": i * size,
                    "flops": step.flops,
                    "flops_6nd": step.flops_6nd,
                    "mixed": step.mixed,
                    "ce": round(ce, 5),
                    "balance": round(aux, 5),
                    "grad": round(norm.item(), 4),
                    "lr_factor": round(schedule(progress), 5),
                    "tokens_por_s": round((i - last) * size / (now - mark)),
                    "segundos": round(elapsed + now - begin, 2),
                    "vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                }
                print(json.dumps(record), file=log, flush=True)
                print(json.dumps(record), flush=True)
                mark, last = now, i
                stats.zero_()
            if (not args.pasos and step.checkpoint) or i == limit:
                name = f"ck_{step.checkpoint:03d}" if not args.pasos else "ck_smoke"
                save_model(net, out / name, step.mixed)
                save_state(resume, net, opts, signature, i, elapsed + time.monotonic() - begin)
                last_resume_t = time.monotonic()
                print("GUARDADO", name, i, flush=True)
                if args.eval_dir and not args.pasos:
                    torch.cuda.synchronize()
                    pause = time.monotonic()
                    torch.cuda.empty_cache()
                    try:
                        evaluate(out, name, args.eval_dir)
                    except subprocess.CalledProcessError:
                        print(f"Evaluación pendiente de reintento para {name}", flush=True)
                    duration = time.monotonic() - pause
                    begin += duration
                    mark += duration
                    print(f"Tiempo de evaluación de {name}: {duration:.1f} s", flush=True)
            elif i < limit and (time.monotonic() - last_resume_t) >= 900:
                save_state(resume, net, opts, signature, i, elapsed + time.monotonic() - begin)
                last_resume_t = time.monotonic()
                print(f"[resume] guardado periódico paso={i}", flush=True)
    torch.cuda.synchronize()
    total = elapsed + time.monotonic() - begin
    if args.pasos:
        summary = {
            k: v for k, v in summary.items() if k not in ("cortes", "filas_por_k", "parametros_activos_media")
        }
        summary.update(
            pasos=limit,
            tokens=limit * size,
            flops=steps[limit - 1].flops,
            flops_6nd=steps[limit - 1].flops_6nd,
        )
    summary.update(
        gpu=torch.cuda.get_device_name(),
        gpus=1,
        segundos=round(total, 3),
        horas_gpu=round(total / 3600, 6),
        tokens_por_s=round(limit * size / total),
        vram_max_gb=round(torch.cuda.max_memory_allocated() / 2**30, 3),
    )
    (out / "resumen.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("RESUMEN", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
