from __future__ import annotations

import csv
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.config import Config
from src.evaluator import EvalResult, evaluate
from src.utils import CSV_HEADERS, format_time


class EarlyStopping:
    """Tracks best mAP by epoch index rather than a separate counter,
    so resuming from checkpoint requires no extra state beyond best_epoch."""

    def __init__(self, patience: int) -> None:
        self.patience = patience
        self.best_map = 0.0
        self.best_epoch = 0

    def epochs_without_improvement(self, current_epoch: int) -> int:
        return current_epoch - self.best_epoch

    def should_stop(self, current_epoch: int) -> bool:
        return self.epochs_without_improvement(current_epoch) >= self.patience

    def update(self, current_map: float, current_epoch: int) -> bool:
        """Returns True if a new best was achieved."""
        if current_map > self.best_map:
            self.best_map = current_map
            self.best_epoch = current_epoch
            return True
        return False


class CheckpointManager:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

    def save_best(self, model: torch.nn.Module) -> None:
        torch.save(model.state_dict(), self.cfg.paths.output_best)

    def save_checkpoint(
        self,
        epoch: int,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        scaler: torch.amp.GradScaler,
        early_stopping: EarlyStopping,
    ) -> None:
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_map": early_stopping.best_map,
                "best_epoch": early_stopping.best_epoch,
            },
            self.cfg.paths.checkpoint,
        )

    def load_checkpoint(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        scaler: torch.amp.GradScaler,
        early_stopping: EarlyStopping,
    ) -> int:
        """Returns the epoch to resume from."""
        ckpt_path = self.cfg.paths.checkpoint
        if not (self.cfg.training.resume and ckpt_path.exists()):
            return 0

        print(f"--- Wznawiam trening z: {ckpt_path} ---")
        ckpt = torch.load(ckpt_path, map_location=self.cfg.device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])

        start_epoch = ckpt["epoch"] + 1
        early_stopping.best_map = ckpt["best_map"]
        early_stopping.best_epoch = ckpt.get("best_epoch", start_epoch)
        return start_epoch


class CsvLogger:
    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path

    def init_if_needed(self, start_epoch: int) -> None:
        if start_epoch == 0 or not self.log_path.exists():
            with open(self.log_path, mode="w", newline="") as f:
                csv.DictWriter(f, fieldnames=CSV_HEADERS).writeheader()

    def log(
        self,
        epoch: int,
        train_loss: float,
        eval_result: EvalResult,
        lr: float,
        duration: float,
    ) -> None:
        s = eval_result.stats
        row = {
            "Epoch": epoch,
            "Train_Loss": round(train_loss, 4),
            "Val_Loss": round(eval_result.val_loss, 4),
            "LR": f"{lr:.6f}",
            "Train_Time_Sec": round(duration, 2),
            "mAP_0.50:0.95_All": round(s[0], 4),
            "mAP_0.50_All": round(s[1], 4),
            "mAP_0.75_All": round(s[2], 4),
            "mAP_Small": round(s[3], 4),
            "mAP_Medium": round(s[4], 4),
            "mAP_Large": round(s[5], 4),
            "AR_1": round(s[6], 4),
            "AR_10": round(s[7], 4),
            "AR_100": round(s[8], 4),
            "AR_Small": round(s[9], 4),
            "AR_Medium": round(s[10], 4),
            "AR_Large": round(s[11], 4),
        }
        with open(self.log_path, mode="a", newline="") as f:
            csv.DictWriter(f, fieldnames=CSV_HEADERS).writerow(row)


def train_one_epoch(
    model: torch.nn.Module,
    data_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    cfg: Config,
) -> float:
    model.train()
    optimizer.zero_grad()
    total_loss = 0.0
    accum_steps = cfg.training.accumulation_steps

    for step, (images, targets) in enumerate(data_loader):
        images = [img.to(cfg.device, non_blocking=True) for img in images]
        targets = [
            {k: v.to(cfg.device, non_blocking=True) for k, v in t.items()}
            for t in targets
        ]

        with torch.amp.autocast("cuda", enabled=cfg.use_amp):
            losses = model(images, targets)
            loss = sum(losses.values()) / accum_steps

        scaler.scale(loss).backward()

        is_last_step = (step + 1) == len(data_loader)
        if (step + 1) % accum_steps == 0 or is_last_step:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        total_loss += loss.item() * accum_steps

    return total_loss / len(data_loader)


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        scaler: torch.amp.GradScaler,
        cfg: Config,
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.scaler = scaler
        self.cfg = cfg

        self.early_stopping = EarlyStopping(patience=cfg.training.patience)
        self.checkpoint_mgr = CheckpointManager(cfg)
        self.csv_logger = CsvLogger(cfg.paths.csv_log)

    def setup(self) -> int:
        start_epoch = self.checkpoint_mgr.load_checkpoint(
            self.model, self.optimizer, self.scheduler, self.scaler, self.early_stopping
        )
        self.csv_logger.init_if_needed(start_epoch)
        return start_epoch

    def run(self) -> None:
        start_epoch = self.setup()
        print(
            f"Start: {self.cfg.device} | "
            f"Efektywny Batch: {self.cfg.training.batch_size * self.cfg.training.accumulation_steps}"
        )

        try:
            self._run_epochs(start_epoch)
        except KeyboardInterrupt:
            print("\n🛑 Przerwano ręcznie. Stan zapisany.")

    def _run_epochs(self, start_epoch: int) -> None:
        for epoch in range(start_epoch, self.cfg.training.epochs):
            epoch_start = time.time()

            train_loss = train_one_epoch(
                self.model, self.train_loader, self.optimizer, self.scaler, self.cfg
            )
            self.scheduler.step()
            current_lr = self.scheduler.get_last_lr()[0]
            epoch_dur = time.time() - epoch_start

            print(f"\n--- Ewaluacja (Epoka {epoch + 1}) ---")
            eval_result = evaluate(self.model, self.val_loader, self.cfg.device)

            is_new_best = self.early_stopping.update(eval_result.map_50_95, epoch)
            if is_new_best:
                self.checkpoint_mgr.save_best(self.model)
                print("✔ Nowy rekord mAP! Zapisano model.")

            no_improve = self.early_stopping.epochs_without_improvement(epoch)
            print(
                f"Epoch {epoch + 1}/{self.cfg.training.epochs} | "
                f"Loss: {train_loss:.4f} | "
                f"Val_Loss: {eval_result.val_loss:.4f} | "
                f"mAP50: {eval_result.map_50:.4f} | "
                f"No improve: {no_improve}/{self.cfg.training.patience} | "
                f"Time: {epoch_dur:.2f}s"
            )

            self.csv_logger.log(epoch + 1, train_loss, eval_result, current_lr, epoch_dur)
            self.checkpoint_mgr.save_checkpoint(
                epoch, self.model, self.optimizer, self.scheduler, self.scaler, self.early_stopping
            )

            if self.early_stopping.should_stop(epoch):
                print(f"\n🛑 Early Stopping! Brak poprawy mAP przez {self.cfg.training.patience} epok. Koniec.")
                break
