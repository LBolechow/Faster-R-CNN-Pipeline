from __future__ import annotations

from dataclasses import dataclass

import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader


@dataclass
class EvalResult:
    stats: list[float]
    val_loss: float

    @property
    def map_50_95(self) -> float:
        return self.stats[0]

    @property
    def map_50(self) -> float:
        return self.stats[1]

    def stats_as_strings(self) -> list[str]:
        return [f"{s:.4f}" for s in self.stats]


def _collect_predictions(outputs: list[dict], targets: list[dict]) -> list[dict]:
    """torchvision detection models output boxes already in original image
    coordinates -- no padding/rescaling needed here, unlike EfficientDet/DETR."""
    predictions = []
    for out, target in zip(outputs, targets):
        img_id = target["image_id"].item()
        for box, score, label in zip(out["boxes"], out["scores"], out["labels"]):
            x1, y1, x2, y2 = box.cpu().numpy()
            predictions.append({
                "image_id": img_id,
                "category_id": int(label),
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "score": float(score),
            })
    return predictions


def _run_coco_eval(coco_gt: COCO, predictions: list[dict]) -> list[float]:
    if not predictions:
        return [0.0] * 12

    coco_dt = coco_gt.loadRes(predictions)
    coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    return list(coco_eval.stats)


@torch.no_grad()
def _compute_loss(model: torch.nn.Module, images: list, targets: list[dict]) -> float:
    """torchvision detection models only return a loss dict in train() mode,
    so we briefly switch modes to get a comparable validation loss."""
    model.train()
    losses = model(images, targets)
    model.eval()
    return sum(losses.values()).item()


def evaluate(
    model: torch.nn.Module,
    data_loader: DataLoader,
    device: torch.device,
) -> EvalResult:
    model.eval()
    coco_gt = data_loader.dataset.coco
    total_val_loss = 0.0
    all_predictions = []

    for images, targets in data_loader:
        images = [img.to(device, non_blocking=True) for img in images]
        targets_on_device = [
            {k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets
        ]

        total_val_loss += _compute_loss(model, images, targets_on_device)

        with torch.no_grad():
            outputs = model(images)
        all_predictions.extend(_collect_predictions(outputs, targets))

    avg_val_loss = total_val_loss / len(data_loader)
    stats = _run_coco_eval(coco_gt, all_predictions)

    return EvalResult(stats=stats, val_loss=avg_val_loss)
