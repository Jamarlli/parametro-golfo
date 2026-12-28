#!/usr/bin/env python3
"""Evalúa con lm-eval los checkpoints de la batería que falten y escribe la tabla de resultados.

Desde la raíz del repositorio:
  python experimentos/loop_k_patron/evaluar_y_resumir.py                 # los 6 runs
  python experimentos/loop_k_patron/evaluar_y_resumir.py k3_ciclo k3_capa
  python experimentos/loop_k_patron/evaluar_y_resumir.py --solo-tabla    # sin evaluar nada

Cada evaluación queda en resultados/loop_k_patron/<run>/lm_eval/ck_XXX/ y la tabla en
resultados/loop_k_patron/tabla_resultados.md.
"""
import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "resultados" / "loop_k_patron"
RUNS = ["k2_ciclo", "k2_capa", "k3_ciclo", "k3_capa", "k4_ciclo", "k4_capa"]
CUTS = ["010", "025", "050", "075", "100"]
# baseline/README.md, minigolfo (examen v1.2, prefix_token_id=1)
BASELINE = {"010": 1.8543, "025": 1.4128, "050": 1.2650, "075": 1.1976, "100": 1.1688}

_spec = importlib.util.spec_from_file_location("bpb_ponderado", ROOT / "evals/bpb_heldout/tools/bpb_ponderado.py")
_bpb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bpb)
PESOS = _bpb.PESOS


def weighted_bpb(folder):
    """Misma cuenta que bpb_ponderado.py; None si no hay resultado completo."""
    found = sorted(folder.rglob("results_*.json"), key=lambda f: f.name)
    if not found:
        return None
    r = json.loads(found[-1].read_text(encoding="utf-8"))
    if r.get("config", {}).get("limit") is not None:
        return None
    bpb = {l: r["results"][f"spanislm_bpb_{l}"]["bits_per_byte,none"] for l in PESOS}
    return sum(PESOS[l] * bpb[l] for l in PESOS), bpb


def evaluate(ck, dest, batch_size):
    cmd = [sys.executable, "-m", "lm_eval", "--model", "hf",
           "--model_args", f"pretrained={ck},prefix_token_id=1",
           "--tasks", "spanislm_bpb_heldout", "--include_path", str(ROOT / "evals/bpb_heldout/tasks"),
           "--batch_size", batch_size, "--output_path", str(dest)]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def fmt(x):
    return "—" if x is None else f"{x:.4f}".replace(".", ",")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", default=RUNS)
    ap.add_argument("--solo-tabla", action="store_true", help="no evalúa, solo resume lo que ya haya")
    ap.add_argument("--batch-size", default="auto")
    args = ap.parse_args()

    rows = []
    for run in args.runs:
        folder = RESULTS / run
        scores = {}
        for cut in CUTS:
            ck, dest = folder / f"ck_{cut}", folder / "lm_eval" / f"ck_{cut}"
            if not (ck / "config.json").exists():
                scores[cut] = None
                continue
            if weighted_bpb(dest) is None and not args.solo_tabla:
                evaluate(ck, dest, args.batch_size)
            got = weighted_bpb(dest)
            scores[cut] = got[0] if got else None
            if got:
                print(run, f"ck_{cut}", " ".join(f"{l}={v:.4f}" for l, v in got[1].items()), f"ponderado={got[0]:.4f}")
        summary = folder / "resumen.json"
        rows.append((run, scores, json.loads(summary.read_text()) if summary.exists() else {}))

    lines = [
        "# Looping puro: número de vueltas y patrón",
        "",
        "BPB ponderado del examen (0,4 es; 0,2 ca, gl y eu) en el minigolfo. Siempre 12 capas efectivas;",
        "`ciclo` repite la pila entera k veces y `capa` repite cada bloque k veces seguidas.",
        "",
        "| Run | k | Patrón | Bloques únicos | Parámetros únicos | 50 M | 125 M | 250 M | 375 M | 500 M | Δ vs baseline | Horas GPU |",
        "|---|:-:|---|:-:|---:|:-:|:-:|:-:|:-:|:-:|:-:|---:|",
        "| baseline | 1 | — | 12 | 97.638.912 | " + " | ".join(fmt(BASELINE[c]) for c in CUTS) + " | — | 2,52 |",
    ]
    for run, scores, s in rows:
        k, patron = run[1:].split("_")
        final = scores.get("100")
        delta = "—" if final is None else f"{final - BASELINE['100']:+.4f}".replace(".", ",")
        params = f"{s['parametros_unicos']:,}".replace(",", ".") if "parametros_unicos" in s else "—"
        unique = s.get("capas_unicas", 12 // int(k))
        hours = str(s["horas_gpu"]).replace(".", ",") if "horas_gpu" in s else "—"
        lines.append(f"| {run} | {k} | {patron} | {unique} | {params} | "
                     + " | ".join(fmt(scores[c]) for c in CUTS) + f" | {delta} | {hours} |")
    lines += ["", "Las horas de GPU no son comparables entre máquinas distintas (el baseline usó 4 RTX 3090).", ""]
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "tabla_resultados.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
