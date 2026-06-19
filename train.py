from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.config import Config
from src.dataset import LegoDataset
from src.model import build_model
from src.trainer import Trainer
from src.utils import collate_fn, set_seed


CONFIG_PATH = Path(__file__).parent / "configs" / "faster_rcnn.yaml"


def build_dataloaders(cfg: Config) -> tuple[DataLoader, DataLoader]:
    train_ds = LegoDataset(cfg.paths.train_images, cfg.paths.train_json)
    val_ds = LegoDataset(cfg.paths.val_images, cfg.paths.val_json)

    loader_kwargs = dict(
        batch_size=cfg.training.batch_size,
        collate_fn=collate_fn,
        num_workers=cfg.dataloader.num_workers,
        pin_memory=cfg.dataloader.pin_memory,
    )
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)

    return train_loader, val_loader


def build_training_components(cfg: Config, model: torch.nn.Module) -> tuple:
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(
        params,
        lr=cfg.training.learning_rate,
        momentum=cfg.training.momentum,
        weight_decay=cfg.training.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.training.epochs)
    scaler = torch.amp.GradScaler(enabled=cfg.use_amp)
    return optimizer, scheduler, scaler


def main() -> None:
    cfg = Config.from_yaml(CONFIG_PATH)
    set_seed(cfg.training.seed)

    train_loader, val_loader = build_dataloaders(cfg)
    model = build_model(cfg)
    optimizer, scheduler, scaler = build_training_components(cfg, model)

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        cfg=cfg,
    )
    trainer.run()


if __name__ == "__main__":
    main()
