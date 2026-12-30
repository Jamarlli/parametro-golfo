#!/usr/bin/env python3
"""Resume todos los runs de la tanda 2: BPB ponderado en los 5 cortes, delta vs 1,1688 y tamaño en disco."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASELINE = 1.1688
CUTS = ["010", "025", "050", "075", "100"]

_spec = importlib.util.spec_from_file_location("bpb_ponderado", ROOT / "evals/bpb_heldout/tools/bpb_ponderado.py")
_bpb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bpb)
PESOS = _bpb.PESOS

RUNS = [
    ("k4_capa", ROOT / "resultados/loop_k_patron/k4_capa"),
    ("n1_doryneon_sin_loop", ROOT / "resultados/tanda2/n1_doryneon_sin_loop"),
    ("n2_doryneon_sin_attnres", ROOT / "resultados/tanda2/n2_doryneon_sin_attnres"),
    ("l1_tbptt", ROOT / "resultados/tanda2/l1_tbptt"),
    ("l2_input_injection", ROOT / "resultados/tanda2/l2_input_injection"),
    ("l3_grt_gate", ROOT / "resultados/tanda2/l3_grt_gate"),
    ("g1_ld20_e80", ROOT / "resultados/tanda2/g1_ld20_e80"),
    ("g2_oec_lr0.0009", ROOT / "resultados/tanda2/g2_oec_lr0.0009"),
]


def bpb_of(folder: Path):
    found = sorted(folder.rglob("results_*.json"), key=lambda f: f.name)
    if not found:
        return None
    r = json.loads(found[-1].read_text(encoding="utf-8"))
    if r.get("config", {}).get("limit") is not None:
        return None
    vals = {l: r["results"][f"spanislm_bpb_{l}"]["bits_per_byte,none"] for l in PESOS}
    return sum(PESOS[l] * vals[l] for l in PESOS)


def dir_gb(path: Path):
    if not path.exists():
        return 0.0
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return total / (1024 ** 3)


def fmt(v):
    return "—" if v is None else f"{v:.4f}".replace(".", ",")


def main():
    lines = [
        "# Tanda 2 — Resultados y tamaño en disco",
        "",
        "| Run | 10 % | 25 % | 50 % | 75 % | **100 % (BPB ↓)** | Δ vs 1,1688 | Tamaño (GB) |",
        "|---|:-:|:-:|:-:|:-:|:-:|:-:|---:|",
        "| baseline | 1,8543 | 1,4128 | 1,2650 | 1,1976 | **1,1688** | — | — |",
    ]
    for name, folder in RUNS:
        scores = {c: bpb_of(folder / "lm_eval" / f"ck_{c}") for c in CUTS}
        final = scores["100"]
        delta = "—" if final is None else f"{final - BASELINE:+.4f}".replace(".", ",")
        gb = f"{dir_gb(folder):.2f}".replace(".", ",")
        lines.append(
            f"| {name} | {fmt(scores['010'])} | {fmt(scores['025'])} | {fmt(scores['050'])} | "
            f"{fmt(scores['075'])} | **{fmt(final)}** | {delta} | {gb} |"
        )
    out = ROOT / "resultados/tanda2/tabla_tanda2.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
