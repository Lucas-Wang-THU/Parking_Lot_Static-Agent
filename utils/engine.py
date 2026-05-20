from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from model.lstm_model import LSTMRegressor
from model.transformer_model import TransformerRegressor


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(cfg: Dict[str, Any], n_features: int, horizon: int) -> nn.Module:
    name = str(cfg["model"]["name"]).lower()
    if name == "lstm":
        return LSTMRegressor(n_features, horizon, cfg["model"]["lstm"])
    if name == "transformer":
        return TransformerRegressor(n_features, horizon, cfg["model"]["transformer"])
    raise ValueError(f"Unknown model.name: {name}")


def select_device(use_amp: bool = False) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    grad_clip: float,
    use_amp: bool,
    scaler: GradScaler | None,
) -> float:
    model.train()
    total = 0.0
    n = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad(set_to_none=True)
        if use_amp and scaler is not None and device.type == "cuda":
            with autocast():
                pred = model(x)
                loss = criterion(pred, y)
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        total += float(loss.item()) * x.size(0)
        n += x.size(0)
    return total / max(n, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total = 0.0
    n = 0
    preds: List[np.ndarray] = []
    gts: List[np.ndarray] = []
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        pred = model(x)
        loss = criterion(pred, y)
        total += float(loss.item()) * x.size(0)
        n += x.size(0)
        preds.append(pred.cpu().numpy())
        gts.append(y.cpu().numpy())
    if not preds:
        return 0.0, np.zeros((0, 1)), np.zeros((0, 1))
    return total / max(n, 1), np.concatenate(preds, axis=0), np.concatenate(gts, axis=0)


def train_loop(
    cfg: Dict[str, Any],
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    run_dir: Path,
    verbose: bool = True,
) -> Dict[str, Any]:
    device = select_device(cfg["train"]["use_amp"])
    model = model.to(device)
    tcfg = cfg["train"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg["weight_decay"]),
    )
    criterion = nn.SmoothL1Loss(beta=1.0)
    sched_type = str(tcfg.get("lr_scheduler", "plateau")).lower()
    scheduler = None
    if sched_type == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(tcfg.get("plateau_factor", 0.5)),
            patience=int(tcfg.get("plateau_patience", 5)),
        )
    elif sched_type == "cosine":
        tmax = tcfg.get("cosine_t_max") or int(tcfg["epochs"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(tmax))

    use_amp = bool(tcfg.get("use_amp", True)) and device.type == "cuda"
    scaler = GradScaler(enabled=use_amp)

    if verbose:
        nparam = sum(p.numel() for p in model.parameters())
        print(
            f"[train] device={device}  AMP={use_amp}  parameters={nparam:,}  "
            f"batches train/val={len(train_loader)}/{len(val_loader)}",
            flush=True,
        )

    best_val = float("inf")
    best_state = None
    patience = int(tcfg["early_stopping_patience"])
    bad = 0
    stopped_early = False
    hist_train: List[float] = []
    hist_val: List[float] = []

    max_epochs = int(tcfg["epochs"])
    for epoch in range(max_epochs):
        tr = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            float(tcfg["grad_clip_norm"]),
            use_amp,
            scaler,
        )
        val_loss, _, _ = evaluate(model, val_loader, criterion, device)
        hist_train.append(tr)
        hist_val.append(val_loss)

        if sched_type == "plateau" and scheduler is not None:
            scheduler.step(val_loss)
        elif sched_type == "cosine" and scheduler is not None:
            scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        is_best = val_loss < best_val - 1e-9
        if val_loss < best_val - 1e-9:
            best_val = val_loss
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1

        if verbose:
            tag = "  *best*" if is_best else ""
            print(
                f"[train] epoch {epoch + 1:4d}/{max_epochs}  "
                f"train_loss={tr:.6f}  val_loss={val_loss:.6f}  lr={lr:.2e}{tag}",
                flush=True,
            )

        if bad >= patience:
            stopped_early = True
            if verbose:
                print(
                    f"[train] early stopping at epoch {epoch + 1} "
                    f"(no val improvement for {patience} epochs).",
                    flush=True,
                )
            break

    if verbose and len(hist_train) == max_epochs:
        print(f"[train] finished all {max_epochs} epochs.", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    ckpt = run_dir / "best_model.pt"
    torch.save({"model": best_state or model.state_dict(), "config": cfg}, ckpt)

    metrics = {
        "best_val_loss": best_val,
        "epochs_ran": len(hist_train),
        "early_stopped": stopped_early,
    }
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return {"history_train": hist_train, "history_val": hist_val, "metrics": metrics}
