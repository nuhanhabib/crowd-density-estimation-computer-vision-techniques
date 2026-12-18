"""Dataset / DataLoader factory. One dataset per run: the two datasets are
never mixed in training."""

from __future__ import annotations

import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from .arbeitsplatz import ArbeitsplatzDataset
from .jhu import JHUCrowdDataset

DATASETS = {
    "arbeitsplatz": ArbeitsplatzDataset,
    "jhu": JHUCrowdDataset,
}


def build_dataset(name: str, root: str, split: str, **kwargs):
    try:
        cls = DATASETS[name.lower()]
    except KeyError:
        raise ValueError(f"unknown dataset {name!r}; choose from {list(DATASETS)}")
    return cls(root=root, split=split, **kwargs)


def collate_eval(batch):
    """Eval images have different sizes, so batch size is 1 and the single
    item is returned unbatched (same as the thesis code)."""
    assert len(batch) == 1, "evaluation loader must use batch_size=1"
    return batch[0]


def collate_train(batch):
    return {
        "image": torch.stack([b["image"] for b in batch]),
        "density": torch.stack([b["density"] for b in batch]),
        "count": torch.stack([b["count"] for b in batch]),
        "name": [b["name"] for b in batch],
    }


def _seed_worker(worker_id: int):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def build_dataloader(name: str, root: str, split: str = "train",
                     batch_size: int = 8, num_workers: int = 4,
                     seed: int = 42, pin_memory: bool = True, **kwargs):
    ds = build_dataset(name, root, split, **kwargs)
    g = torch.Generator()
    g.manual_seed(seed)
    if ds.is_train:
        # no persistent workers: they are seeded again from ``g`` every epoch,
        # which the trainer needs to resume with the same random crops
        return DataLoader(ds, batch_size=batch_size, shuffle=True,
                          num_workers=num_workers, pin_memory=pin_memory,
                          drop_last=True, collate_fn=collate_train,
                          worker_init_fn=_seed_worker, generator=g)
    return DataLoader(ds, batch_size=1, shuffle=False, num_workers=num_workers,
                      pin_memory=pin_memory, collate_fn=collate_eval)
