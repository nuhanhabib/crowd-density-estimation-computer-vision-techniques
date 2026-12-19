"""Exponential moving average of the model weights.

The count error of a single epoch depends on where the last steps happened to
leave the overall scale of the density maps. The averaged weights change more
slowly, so validation is less noisy and the chosen checkpoint less random.
"""

from __future__ import annotations

import copy

import torch


class ModelEMA:
    def __init__(self, model, decay: float = 0.999):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model) -> None:
        self.updates += 1
        # a short memory at first, so the initial weights are forgotten quickly
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))
        for avg, new in zip(self.model.state_dict().values(), model.state_dict().values()):
            if avg.is_floating_point():  # weights and batch-norm statistics
                avg.lerp_(new.detach().to(avg.dtype), 1 - d)
            else:
                avg.copy_(new)

    def state_dict(self) -> dict:
        return {"model": self.model.state_dict(), "updates": self.updates}

    def load_state_dict(self, state: dict) -> None:
        self.model.load_state_dict(state["model"])
        self.updates = state["updates"]
