from __future__ import annotations

import os
import pickle
import zipfile
from pathlib import Path

import torch


def _previous(path: Path) -> Path:
    return path.with_name(f"{path.stem}_prev{path.suffix}")


def save_checkpoint(path, keep_previous: bool = False, **state) -> None:
    """Write to a temporary file, flush it to disk, then rename it, so a power
    cut leaves either the old or the new checkpoint. ``keep_previous`` also
    keeps the last one as ``<name>_prev.pt``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    if keep_previous and path.exists():
        path.replace(_previous(path))
    tmp.replace(path)
    if os.name == "posix":  # make the renames durable too
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def load_checkpoint(path, map_location="cpu") -> dict:
    return torch.load(path, map_location=map_location, weights_only=False)


def load_latest_checkpoint(run_dir, map_location="cpu"):
    """Newest readable checkpoint of a run: ``last.pt``, else ``last_prev.pt``.
    Returns (path, checkpoint), or (None, None) when the run has none yet."""
    last = Path(run_dir) / "last.pt"
    found = [p for p in (last, _previous(last)) if p.exists()]
    for p in found:
        try:
            return p, load_checkpoint(p, map_location)
        except (RuntimeError, EOFError, OSError, pickle.UnpicklingError,
                zipfile.BadZipFile) as e:
            print(f"cannot read {p} ({type(e).__name__}), trying an older checkpoint")
    if found:
        raise RuntimeError(f"no readable checkpoint in {run_dir}; restore one from a "
                           "backup, or delete the folder to start this run again")
    return None, None


def load_model_weights(model, path, map_location="cpu") -> dict:
    """Load weights from one of our checkpoints, or from a checkpoint of the
    original scripts (same ``model`` key and state-dict names)."""
    ckpt = load_checkpoint(path, map_location)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state)
    return ckpt
