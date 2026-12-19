"""Training loop (thesis Sec 4.10, original train_csrnetpp.py):

Adam with two parameter groups (backbone / new layers), linear warm-up then
cosine decay per epoch, gradient clipping, validation on the *validation*
split every ``val_every`` epochs, best checkpoint by validation MAE. The test
split is never used here.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import torch
from torch.optim import Adam, AdamW

from ..data import build_dataloader
from ..losses import build_loss
from ..metrics import evaluate_model
from ..models import build_model, count_parameters, get_param_groups
from ..utils import env_info, save_config, set_seed
from .checkpoint import load_checkpoint, load_latest_checkpoint, save_checkpoint
from .ema import ModelEMA
from .scheduler import build_scheduler


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def data_kwargs(data_cfg: dict) -> dict:
    """Split a data config into build_dataloader keyword arguments."""
    kw = dict(data_cfg)
    name, root = kw.pop("dataset"), kw.pop("root")
    return name, root, kw


class Trainer:
    def __init__(self, cfg: dict, run_dir, resume: str = None):
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = open(self.run_dir / "train.log", "a")
        tcfg = cfg.get("train", {})
        self.seed = cfg.get("seed", 42)
        self.deterministic = tcfg.get("deterministic", False)
        set_seed(self.seed, self.deterministic)
        self.device = pick_device(cfg.get("device", "auto"))

        # ---- data ----------------------------------------------------
        name, root, kw = data_kwargs(cfg["data"])
        batch_size = kw.pop("batch_size", 8)
        num_workers = kw.pop("num_workers", 4)
        val_split = kw.pop("val_split", "valid")
        kw.pop("test_split", None)
        pin = self.device.type == "cuda"
        self.train_loader = build_dataloader(name, root, "train", batch_size=batch_size,
                                             num_workers=num_workers, seed=cfg.get("seed", 42),
                                             pin_memory=pin, **kw)
        eval_kw = {k: v for k, v in kw.items()
                   if k in ("downsample_ratio", "density_mode", "max_image_side",
                            "preserve_count", "cache_dir")}
        self.val_loader = build_dataloader(name, root, val_split, num_workers=num_workers,
                                           pin_memory=pin, **eval_kw)

        # ---- model / loss / optimiser ----------------------------------
        mcfg = dict(cfg["model"])
        self.model = build_model(mcfg.pop("name"), **mcfg).to(self.device)
        lcfg = dict(cfg["loss"])
        # weight of the scalar-count branch (dual-head models such as MambaVision-Count)
        self.count_head_weight = lcfg.pop("count_head_weight", 1.0)
        self.loss_fn = build_loss(lcfg.pop("name"), **lcfg)
        ocfg = cfg.get("optim", {})
        groups = get_param_groups(self.model, ocfg.get("backbone_lr", 1e-5),
                                  ocfg.get("new_layers_lr", 1e-4),
                                  ocfg.get("weight_decay", 5e-4))
        opt_cls = AdamW if ocfg.get("optimizer", "adam").lower() == "adamw" else Adam
        self.optimizer = opt_cls(groups)
        self.epochs = tcfg.get("epochs", 30)
        self.scheduler = build_scheduler(self.optimizer, self.epochs,
                                         ocfg.get("warmup_epochs", 5),
                                         ocfg.get("warmup_start_factor", 0.1),
                                         ocfg.get("min_lr", 1e-6))
        self.grad_clip = ocfg.get("grad_clip", 1.0)
        self.amp = bool(tcfg.get("amp", False)) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        # optional weight averaging: validate and keep the averaged weights
        decay = tcfg.get("ema_decay")
        self.ema = ModelEMA(self.model, decay) if decay else None
        self.val_every = tcfg.get("val_every", 3)
        self.save_every = tcfg.get("save_every", 0)
        self.log_every = tcfg.get("log_every", 50)
        self.max_iters = tcfg.get("max_iters_per_epoch")  # for quick smoke tests
        self.max_val_images = tcfg.get("max_val_images")

        self.start_epoch, self.best_mae, self.best_epoch = 1, float("inf"), None
        if resume:
            self._resume(resume)

        params = count_parameters(self.model)
        save_config(cfg, self.run_dir / "config.yaml")
        with open(self.run_dir / "env.json", "w") as f:
            json.dump({**env_info(), "parameters": params,
                       "train_items": len(self.train_loader.dataset),
                       "val_images": len(self.val_loader.dataset)}, f, indent=2)
        self.log(f"run dir: {self.run_dir}")
        self.log(f"device: {self.device}  amp: {self.amp}")
        self.log(f"model: {cfg['model']['name']}  params: total {params['total'] / 1e6:.4f}M, "
                 f"new {params['new'] / 1e6:.4f}M")
        self.log(f"train items: {len(self.train_loader.dataset)}  "
                 f"val images: {len(self.val_loader.dataset)}")

    # ------------------------------------------------------------------
    def log(self, msg: str):
        print(msg, flush=True)
        self.log_file.write(msg + "\n")
        self.log_file.flush()

    def _resume(self, path):
        """``path`` is a checkpoint, or "auto" for the newest one in the run folder."""
        if str(path) == "auto":
            path, ckpt = load_latest_checkpoint(self.run_dir, self.device)
            if ckpt is None:
                return
        else:
            ckpt = load_checkpoint(path, self.device)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        if self.ema:
            if ckpt.get("ema"):
                self.ema.load_state_dict(ckpt["ema"])
            else:
                self.ema = ModelEMA(self.model, self.ema.decay)
        if ckpt.get("scaler"):  # empty when the run did not use amp
            self.scaler.load_state_dict(ckpt["scaler"])
        self.start_epoch = ckpt["epoch"] + 1
        self.best_mae = ckpt.get("best_mae", self.best_mae)
        self.best_epoch = ckpt.get("best_epoch")
        self._trim_history()
        self.log(f"resumed from {path} at epoch {self.start_epoch}, best MAE {self.best_mae:.2f}")

    def _trim_history(self):
        """Drop rows of epochs that will run again (after falling back to an
        older checkpoint)."""
        path = self.run_dir / "history.csv"
        if not path.exists():
            return
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames
            rows = [r for r in reader if (r["epoch"] or "").isdigit()
                    and int(r["epoch"]) < self.start_epoch]
        if fields:
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)

    def _seed_epoch(self, epoch):
        """Seed every epoch by its number (epoch 1 uses the run seed), so a
        resumed run sees the same batches and crops as an uninterrupted one
        instead of repeating those of epoch 1."""
        seed = self.seed + epoch - 1
        set_seed(seed, self.deterministic)
        self.train_loader.generator.manual_seed(seed)

    def _state(self, epoch, **extra):
        state = dict(epoch=epoch, model=self.model.state_dict(),
                     optimizer=self.optimizer.state_dict(),
                     scheduler=self.scheduler.state_dict(), scaler=self.scaler.state_dict(),
                     best_mae=self.best_mae, best_epoch=self.best_epoch,
                     config=self.cfg)
        if self.ema:
            state["ema"] = self.ema.state_dict()
        return {**state, **extra}

    # ------------------------------------------------------------------
    def train_one_epoch(self, epoch):
        self._seed_epoch(epoch)
        self.model.train()
        sums, n, t0 = {}, 0, time.time()
        total_steps = len(self.train_loader)
        if self.max_iters:
            total_steps = min(total_steps, self.max_iters)
        for step, batch in enumerate(self.train_loader):
            if step >= total_steps:
                break
            images = batch["image"].to(self.device, non_blocking=True)
            gt = batch["density"].to(self.device, non_blocking=True)
            with torch.autocast(self.device.type, enabled=self.amp):
                out = self.model(images)
            log_count = None
            if isinstance(out, tuple):  # dual-head model: (density, log(1 + count))
                out, log_count = out
            loss, parts = self.loss_fn(out.float(), gt)
            if log_count is not None:
                target = torch.log1p(gt.sum(dim=(1, 2, 3)))
                head = (log_count.float() - target).abs().mean()
                loss = loss + self.count_head_weight * head
                parts = {**parts, "count_head": head.item()}
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch} step {step}")
            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            if self.grad_clip:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.ema:
                self.ema.update(self.model)

            bs = images.size(0)
            n += bs
            sums["loss"] = sums.get("loss", 0.0) + loss.item() * bs
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v * bs
            if self.log_every and (step + 1) % self.log_every == 0:
                avg = " ".join(f"{k}={v / n:.4f}" for k, v in sums.items())
                self.log(f"[epoch {epoch:3d} | step {step + 1:5d}/{total_steps}] {avg} "
                         f"({n / (time.time() - t0):.1f} img/s)")
        return {k: v / max(n, 1) for k, v in sums.items()}, time.time() - t0

    def _write_history(self, row):
        path = self.run_dir / "history.csv"
        new = not path.exists()
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

    def fit(self):
        for epoch in range(self.start_epoch, self.epochs + 1):
            train_stats, secs = self.train_one_epoch(epoch)
            self.scheduler.step()
            lrs = [g["lr"] for g in self.optimizer.param_groups]
            row = {"epoch": epoch, "time_s": round(secs, 1),
                   "lr_backbone": lrs[0], "lr_new": lrs[-1],
                   **{f"train_{k}": v for k, v in train_stats.items()},
                   "val_mae": "", "val_rmse": ""}
            if self.ema:
                row["val_mae_raw"] = ""
            self.log(f"[epoch {epoch:3d}] train loss={train_stats.get('loss', 0):.4f} "
                     f"lr={lrs[0]:.2e}/{lrs[-1]:.2e} ({secs:.0f}s)")

            if epoch % self.val_every == 0 or epoch == self.epochs:
                loader = self.val_loader
                if self.max_val_images:
                    loader = torch.utils.data.DataLoader(
                        torch.utils.data.Subset(self.val_loader.dataset,
                                                range(min(self.max_val_images,
                                                          len(self.val_loader.dataset)))),
                        batch_size=1, collate_fn=self.val_loader.collate_fn)
                net = self.ema.model if self.ema else self.model
                metrics, _ = evaluate_model(net, loader, self.device, full=False)
                if self.ema:  # for comparison only, never used to choose the checkpoint
                    raw, _ = evaluate_model(self.model, loader, self.device, full=False)
                    row["val_mae_raw"] = raw["mae"]
                row["val_mae"], row["val_rmse"] = metrics["mae"], metrics["rmse"]
                self.log(f"[epoch {epoch:3d}] VAL MAE={metrics['mae']:.2f} "
                         f"RMSE={metrics['rmse']:.2f}"
                         + (f" (without averaging: MAE={raw['mae']:.2f})" if self.ema else ""))
                if metrics["mae"] < self.best_mae:
                    self.best_mae, self.best_epoch = metrics["mae"], epoch
                    save_checkpoint(self.run_dir / "best.pt",
                                    **self._state(epoch, val_metrics=metrics,
                                                  model=net.state_dict()))
                    self.log(f"  new best -> {self.run_dir / 'best.pt'} (MAE={self.best_mae:.2f})")

            save_checkpoint(self.run_dir / "last.pt", keep_previous=True,
                            **self._state(epoch))
            if self.save_every and epoch % self.save_every == 0:
                save_checkpoint(self.run_dir / f"epoch_{epoch:03d}.pt", **self._state(epoch))
            self._write_history(row)

        summary = {"best_val_mae": self.best_mae, "best_epoch": self.best_epoch,
                   "epochs": self.epochs}
        with open(self.run_dir / "train_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        self.log(f"done. best val MAE {self.best_mae:.2f} at epoch {self.best_epoch}")
        return summary
