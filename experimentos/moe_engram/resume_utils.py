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


def iter_rows_500k(
    dataset_id: str,
    revision: str,
    ctx_len: int = 1000,
    skip_rows: int = 0,
    max_unique_rows: int = 500_000,
):
    """Itera estrictamente sobre las primeras `max_unique_rows` filas en orden secuencial, repitiendo en bucle.

    Cumple la regla oficial de Minigolfo (máx. 500.000 filas distintas) y soporta `skip_rows`
    instantáneo saltando shards y row-groups completos de Parquet al reanudar.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    paths = [
        hf_hub_download(
            dataset_id,
            f"data/train-{shard:05d}-of-00004.parquet",
            repo_type="dataset",
            revision=revision,
        )
        for shard in range(4)
    ]

    pos_in_epoch = int(skip_rows) % int(max_unique_rows)
    while True:
        yielded_this_epoch = 0
        rem = pos_in_epoch
        for path in paths:
            if yielded_this_epoch + rem >= max_unique_rows:
                break
            pf = pq.ParquetFile(path)
            n_shard = pf.metadata.num_rows
            if rem >= n_shard:
                rem -= n_shard
                yielded_this_epoch += n_shard
                continue
            for rg in range(pf.num_row_groups):
                if yielded_this_epoch >= max_unique_rows:
                    break
                n_rg = pf.metadata.row_group(rg).num_rows
                if rem >= n_rg:
                    rem -= n_rg
                    yielded_this_epoch += n_rg
                    continue
                tbl = pf.read_row_group(rg, columns=["tokens"])
                col = tbl.column("tokens")
                flat = col.combine_chunks().flatten().to_numpy(zero_copy_only=False)
                arr = flat.reshape(len(col), -1)
                start_idx = rem
                yielded_this_epoch += rem
                rem = 0
                take = min(len(arr) - start_idx, max_unique_rows - yielded_this_epoch)
                for row in arr[start_idx : start_idx + take]:
                    yielded_this_epoch += 1
                    yield np.asarray(row[: ctx_len + 1], dtype=np.int64)
        pos_in_epoch = 0
