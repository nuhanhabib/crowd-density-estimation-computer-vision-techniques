from __future__ import annotations

from pathlib import Path

import torch


def save_checkpoint(path, **state) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_checkpoint(path, map_location="cpu") -> dict:
    return torch.load(path, map_location=map_location, weights_only=False)


def load_model_weights(model, path, map_location="cpu") -> dict:
    """Load weights from one of our checkpoints, or from a checkpoint of the
    original scripts (same ``model`` key and state-dict names)."""
    ckpt = load_checkpoint(path, map_location)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state)
    return ckpt
