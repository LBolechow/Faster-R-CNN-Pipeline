from __future__ import annotations

from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from src.config import Config


def build_model(cfg: Config):
    model = fasterrcnn_resnet50_fpn(
        weights="DEFAULT",
        min_size=cfg.model.min_size,
        max_size=cfg.model.max_size,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, cfg.model.num_classes)
    return model.to(cfg.device)
