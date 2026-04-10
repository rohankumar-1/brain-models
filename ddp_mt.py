"""
Distributed multi-task training for ScaledEfficientClassifierMT (VAE + binary heads).

Run from the repo root, for example:
  torchrun --nproc_per_node=2 ddp_mt.py
"""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.distributed import destroy_process_group, init_process_group
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from scaled_efficientnet import ScaledEfficientClassifierMT
from utils import Scan3DDataset, FEATS

# --- Data / task configuration (edit paths and columns for your runs) ---

TRAIN_CSV = "data/mt_train_4.csv"
VAL_CSV = "data/mt_val_4.csv"
NIFTI_DIR = "./processed_nifti/"
CHECKPOINT_PATH = "models/weights/mt_vae_nifti.pt"

LABEL_COLS = ["Target", "Atrophy", "Other"]
TASK_NAMES = ["hematoma", "atrophy", "other"]

# Training hyperparameters
BATCH_SIZE_TRAIN = 8
BATCH_SIZE_VAL = 8
NUM_WORKERS_TRAIN = 16
NUM_WORKERS_VAL = 4
MAX_EPOCHS = 300
LR = 1e-4
WEIGHT_DECAY = 0.01
BETA_KL = 1e-12
VAE_WEIGHT = 0.01
CLF_WEIGHT = 1.0
LATENT_DIM = 512
IN_CHANNELS = 32
EARLY_STOP_PATIENCE = 20
MIN_EPOCHS_BEFORE_EARLY_STOP = 10
GRAD_CLIP_NORM = 1.0

POS_WEIGHTS = {
    "hematoma": 1.65,
    "atrophy": 0.35,
    "other": 0.35,
}


def ddp_setup() -> None:
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    init_process_group(backend="nccl")


def cleanup() -> None:
    destroy_process_group()


def labels_matrix_to_task_dict(labels: torch.Tensor, task_names: list[str]) -> dict[str, torch.Tensor]:
    """Map a [B, num_tasks] label tensor to per-task 1D tensors."""
    return {task_names[i]: labels[:, i] for i in range(len(task_names))}


def forward_and_loss(
    model: torch.nn.Module,
    x: torch.Tensor,
    tab: torch.Tensor,
    labels: torch.Tensor,
    task_names: list[str],
    beta: float,
    pos_weights: dict[str, float],
) -> dict[str, Any]:
    """Forward pass (DDP-aware) and loss from ``ScaledEfficientClassifierMT``."""
    core = model.module if isinstance(model, DDP) else model
    modalities = {"img": x, "tab": tab}
    outputs = model(modalities)
    targets = {
        "img": x,
        "task_labels": labels_matrix_to_task_dict(labels, task_names),
    }
    return core.loss(outputs, targets, beta=beta, pos_weights=pos_weights)


class Trainer:
    """DDP trainer for ScaledEfficientClassifierMT."""

    def __init__(
        self,
        model: ScaledEfficientClassifierMT,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        snapshot_path: str,
        max_epochs: int,
        device: int,
        task_names: list[str],
        beta: float = 1.0,
        pos_weights: dict[str, float] | None = None,
    ):
        self.device = device
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.snapshot_path = snapshot_path
        self.max_epochs = max_epochs
        self.task_names = task_names
        self.beta = beta
        self.pos_weights = pos_weights or {name: 1.0 for name in task_names}

        self.epochs_run = 0

        self.model = model.to(device)
        if os.path.exists(snapshot_path):
            self._load_snapshot(snapshot_path)

        self.model = DDP(self.model, device_ids=[device])

    def _load_snapshot(self, path: str) -> None:
        loc = f"cuda:{self.device}"
        state = torch.load(path, map_location=loc)
        self.model.load_state_dict(state)
        print(f"Loaded checkpoint from {path}")

    def _run_batch(self, x: torch.Tensor, tab: torch.Tensor, labels: torch.Tensor) -> tuple[float, float, float, float, float]:
        x = x.to(self.device)
        tab = tab.float().to(self.device)
        labels = labels.to(self.device)

        self.optimizer.zero_grad()

        losses = forward_and_loss(
            self.model,
            x,
            tab,
            labels,
            self.task_names,
            beta=self.beta,
            pos_weights=self.pos_weights,
        )
        losses["total_loss"].backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=GRAD_CLIP_NORM)
        self.optimizer.step()

        return (
            float(losses["total_loss"].detach()),
            float(losses["vae_loss"].detach()),
            float(losses["recon_loss"].detach()),
            float(losses["kl_loss"].detach()),
            float(losses["clf_loss"].detach()),
        )

    @torch.no_grad()
    def _validate(self) -> dict[str, float] | None:
        if self.device != 0:
            return None

        self.model.eval()

        totals = {k: 0.0 for k in ("loss", "vae_loss", "recon_loss", "kl_loss", "clf_loss")}
        all_logits: dict[str, list[torch.Tensor]] = {n: [] for n in self.task_names}
        all_labels: dict[str, list[torch.Tensor]] = {n: [] for n in self.task_names}

        for x, tab, labels in self.val_loader:
            x = x.to(self.device)
            tab = tab.float().to(self.device)
            labels = labels.to(self.device)

            modalities = {"img": x, "tab": tab}
            outputs = self.model(modalities)
            core = self.model.module
            targets = {
                "img": x,
                "task_labels": labels_matrix_to_task_dict(labels, self.task_names),
            }
            batch_losses = core.loss(
                outputs,
                targets,
                beta=self.beta,
                pos_weights=self.pos_weights,
            )

            totals["loss"] += float(batch_losses["total_loss"].detach())
            totals["vae_loss"] += float(batch_losses["vae_loss"].detach())
            totals["recon_loss"] += float(batch_losses["recon_loss"].detach())
            totals["kl_loss"] += float(batch_losses["kl_loss"].detach())
            totals["clf_loss"] += float(batch_losses["clf_loss"].detach())

            task_logits = outputs["task_logits"]
            for i, name in enumerate(self.task_names):
                all_logits[name].append(task_logits[name].detach().cpu())
                all_labels[name].append(labels[:, i].detach().cpu())

        n = len(self.val_loader)
        metrics = {k: totals[k] / n for k in totals}

        for name in self.task_names:
            logits = torch.cat(all_logits[name]).squeeze(-1).numpy()
            y = torch.cat(all_labels[name]).numpy()
            try:
                metrics[f"auc_{name}"] = float(roc_auc_score(y, logits))
            except ValueError:
                metrics[f"auc_{name}"] = float("nan")

        return metrics

    def _save_checkpoint(self, epoch: int) -> None:
        _ = epoch
        torch.save(self.model.module.state_dict(), self.snapshot_path)

    def train(self) -> None:
        best_val_loss = float("inf")
        no_improve = 0

        for epoch in range(self.epochs_run, self.max_epochs):
            if isinstance(self.train_loader.sampler, DistributedSampler):
                self.train_loader.sampler.set_epoch(epoch)
            self.model.train()

            train_sums = {"loss": 0.0, "vae": 0.0, "recon": 0.0, "kl": 0.0, "clf": 0.0}
            pbar = tqdm(
                self.train_loader,
                desc=f"Epoch {epoch}",
                disable=self.device != 0,
            )
            for x, tab, labels in pbar:
                loss, vae, recon, kl, clf = self._run_batch(x, tab, labels)
                train_sums["loss"] += loss
                train_sums["vae"] += vae
                train_sums["recon"] += recon
                train_sums["kl"] += kl
                train_sums["clf"] += clf

            nb = len(self.train_loader)
            avg = {k: train_sums[k] / nb for k in train_sums}

            val_metrics = self._validate()

            if self.device == 0 and val_metrics is not None:
                auc_parts = " | ".join(
                    f"{t}: {val_metrics.get(f'auc_{t}', float('nan')):.4f}" for t in self.task_names
                )
                print(
                    f"Epoch {epoch:3d} | "
                    f"Train loss: {avg['loss']:.4f} "
                    f"(VAE {avg['vae']:.4f}, recon {avg['recon']:.4f}, KL {avg['kl']:.4f}, clf {avg['clf']:.4f}) | "
                    f"Val loss: {val_metrics['loss']:.4f} | AUC: {auc_parts}"
                )

                if epoch > MIN_EPOCHS_BEFORE_EARLY_STOP:
                    if val_metrics["loss"] < best_val_loss:
                        best_val_loss = val_metrics["loss"]
                        self._save_checkpoint(epoch)
                        no_improve = 0
                        print("  → New best model saved.")
                    else:
                        no_improve += 1
                        if no_improve >= EARLY_STOP_PATIENCE:
                            print("  → Early stopping.")
                            break
                else:
                    no_improve = 0


def main() -> None:
    ddp_setup()

    rank = int(os.environ["LOCAL_RANK"])
    device = int(os.environ["LOCAL_RANK"])

    train_scans = pd.read_csv(TRAIN_CSV)
    val_scans = pd.read_csv(VAL_CSV)

    print(f"Rank {rank} | Train: {len(train_scans)} | Val: {len(val_scans)}")

    train_set = Scan3DDataset(
        patient_ids=train_scans["AccessionNumber"].astype(str).tolist(),
        labels=train_scans[LABEL_COLS].values.astype("int"),
        tabular=train_scans[FEATS],
        data_dir=NIFTI_DIR,
        augment=True,
        aug_level="heavy",
    )

    val_set = Scan3DDataset(
        patient_ids=val_scans["AccessionNumber"].astype(str).tolist(),
        labels=val_scans[LABEL_COLS].values.astype("int"),
        tabular=val_scans[FEATS],
        data_dir=NIFTI_DIR,
        augment=False,
    )

    train_loader = DataLoader(
        train_set,
        batch_size=BATCH_SIZE_TRAIN,
        sampler=DistributedSampler(train_set, shuffle=True),
        num_workers=NUM_WORKERS_TRAIN,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_set,
        batch_size=BATCH_SIZE_VAL,
        shuffle=False,
        num_workers=NUM_WORKERS_VAL,
        pin_memory=True,
    )

    model = ScaledEfficientClassifierMT(
        num_tasks=len(TASK_NAMES),
        in_channels=IN_CHANNELS,
        latent_dim=LATENT_DIM,
        tab_dim=len(FEATS),
        vae_weight=VAE_WEIGHT,
        clf_weight=CLF_WEIGHT,
    )
    model.set_task_names(TASK_NAMES)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        snapshot_path=CHECKPOINT_PATH,
        max_epochs=MAX_EPOCHS,
        device=device,
        task_names=TASK_NAMES,
        beta=BETA_KL,
        pos_weights=POS_WEIGHTS,
    )

    trainer.train()
    cleanup()


if __name__ == "__main__":
    main()
