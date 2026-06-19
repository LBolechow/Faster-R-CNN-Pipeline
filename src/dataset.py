from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from pycocotools.coco import COCO
from torch.utils.data import Dataset
from torchvision.transforms import functional as F


class LegoDataset(Dataset):
    """
    Unlike the EfficientDet/DETR variants, this dataset uses raw COCO
    category_id values directly as labels (no remapping), since
    torchvision's Faster R-CNN reserves index 0 for background and
    expects foreground classes to start at 1 -- which matches COCO's
    category_id convention as long as ids are contiguous from 1.
    """

    def __init__(self, img_dir: str | Path, ann_path: str | Path) -> None:
        self.img_dir = Path(img_dir)
        self.coco = COCO(str(ann_path))
        self.ids = sorted(self.coco.imgs.keys())

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict]:
        img_id = self.ids[index]
        image = self._load_image(img_id)
        boxes, labels = self._load_annotations(img_id)

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([img_id]),
            "iscrowd": torch.zeros(len(labels), dtype=torch.int64),
        }
        return F.to_tensor(image), target

    def _load_image(self, img_id: int) -> Image.Image:
        img_info = self.coco.loadImgs(img_id)[0]
        return Image.open(self.img_dir / img_info["file_name"]).convert("RGB")

    def _load_annotations(self, img_id: int) -> tuple[list, list]:
        anns = self.coco.loadAnns(self.coco.getAnnIds(imgIds=img_id))
        boxes, labels = [], []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            boxes.append([x, y, x + w, y + h])
            labels.append(ann["category_id"])
        return boxes, labels
