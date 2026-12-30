"""Utilidades de checkpoint de reanudación atómico y rotatorio (conserva los 2 últimos)."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch


RESUME_LATEST = "resume_latest.pt"
RESUME_PREV = "resume_prev.pt"
RESUME_TMP = "resume_tmp.pt"


def capture_rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(rng: dict | None) -> None:
    if not rng:
        return
    if "python" in rng and rng["python"] is not None:
        random.setstate(rng["python"])
    if "numpy" in rng and rng["numpy"] is not None:
        np.random.set_state(rng["numpy"])
    if "torch" in rng and rng["torch"] is not None:
        torch.set_rng_state(rng["torch"].cpu())
    if torch.cuda.is_available() and rng.get("cuda"):
        cuda_states = [s.cpu() for s in rng["cuda"]]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)


def save_resume_checkpoint(out_dir: Path, payload: dict) -> Path:
    """Guarda atómicamente en resume_latest.pt rotando el anterior a resume_prev.pt (máx. 2)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = out_dir / RESUME_TMP
    latest_path = out_dir / RESUME_LATEST
    prev_path = out_dir / RESUME_PREV

    torch.save(payload, tmp_path)
    if latest_path.exists():
        os.replace(latest_path, prev_path)
    os.replace(tmp_path, latest_path)
    return latest_path


def load_resume_checkpoint(out_dir: Path) -> tuple[dict | None, Path | None]:
    """Carga resume_latest.pt, con fallback a resume_prev.pt si el más reciente estuviera corrupto."""
    for name in (RESUME_LATEST, RESUME_PREV):
        p = out_dir / name
        if not p.exists():
            continue
        try:
            state = torch.load(p, map_location="cpu", weights_only=False)
            if isinstance(state, dict) and "step" in state and "model" in state:
                return state, p
        except Exception as exc:
            print(f"[AVISO] Checkpoint de reanudación dañado ({p.name}): {exc}", flush=True)
    return None, None


def cleanup_resume_checkpoints(out_dir: Path) -> None:
    """Borra checkpoints temporales de reanudación al concluir correctamente el run."""
    for name in (RESUME_TMP, RESUME_LATEST, RESUME_PREV):
        p = out_dir / name
        if p.exists():
            try:
                p.unlink()
            except OSError:
                pass
