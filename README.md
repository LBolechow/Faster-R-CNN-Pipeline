# LEGO Brick Detection with Faster R-CNN

Part of a broader comparative study on CNN vs. Transformer-based object detection architectures. This repo contains the Faster R-CNN (ResNet-50 FPN) training pipeline, built on torchvision's detection module, with a custom data pipeline and COCO-format evaluation.

For context on the full study and dataset, see the [EfficientDet D1 repo](#).

## The Model

Faster R-CNN is the two-stage baseline in this comparison: a Region Proposal Network first proposes candidate boxes, then a second stage classifies and refines them. It predates every other architecture in the study by several years and was included specifically as the classic reference point against which newer single-stage CNN (EfficientDet, YOLOv8) and transformer-based (RT-DETR, Deformable DETR) approaches are measured.

In this study, Faster R-CNN ended up with the **lowest mAP on both validation and test sets** among all five architectures, and the **slowest inference time**. It's a useful reminder that two-stage detectors carry a real cost in both accuracy and speed when measured against modern single-stage and transformer alternatives, at least at this image resolution and dataset scale.

## The Study

Five architectures compared on a custom synthetic LEGO dataset:

**CNN-based:** Faster R-CNN (ResNet-50), EfficientDet D1, YOLOv8s

**Transformer-based:** RT-DETR-L, Deformable DETR

All trained under matched conditions: same effective batch size (16), AMP enabled, deterministic cuDNN, RTX 4060 8GB. Faster R-CNN uses SGD rather than AdamW, following torchvision's standard recipe for this architecture.

## Dataset

600 synthetic images generated in BrickPoint Studio 2.0, each containing all 10 brick classes. 6000 annotated instances total, annotated in CVAT.

**10 brick classes across two groups:**

Geometrically similar: `2x2`, `2x3`, `1x1`, `1x2`, `1x3`, `2x2corner`, `1x1round`, `1x1curved`

Unique shapes: `2x2roundtile`, `panel1x2x1`

Dataset split into four size variants (100 / 200 / 400 / 600 images) to measure scaling behavior.

## Results

### Validation set (best checkpoint, 600 images)

| Model | mAP@50 | mAP@50-95 | Train time |
|---|---|---|---|
| RT-DETR-L | 0.946 | **0.885** | 898s |
| YOLOv8s | 0.949 | 0.873 | **188s** |
| EfficientDet D1 | 0.951 | 0.848 | 1218s |
| Deformable DETR | 0.923 | 0.815 | 3023s |
| **Faster R-CNN** | 0.891 | 0.767 | 1508s |

### Test set (600 images, harder scenes)

| Model | mAP@50 | mAP@50-95 | Inference [ms/img] |
|---|---|---|---|
| Deformable DETR | 0.664 | 0.566 | 79.2 |
| RT-DETR-L | 0.717 | 0.653 | 21.2 |
| YOLOv8s | 0.690 | 0.607 | **8.8** |
| EfficientDet D1 | 0.655 | 0.555 | 29.7 |
| **Faster R-CNN** | 0.556 | 0.446 | 79.2 |

The test set contained harder scenes than validation: overlapping bricks, varied lighting, and brick types not seen during training. Faster R-CNN's relative ranking didn't change between validation and test, unlike Deformable DETR, suggesting its lower ceiling is architectural rather than a generalization issue.

## Key Implementation Notes

**Class indexing:** Unlike the EfficientDet/DETR pipelines in this study, this dataset uses raw COCO `category_id` values directly as labels, with no remapping step. torchvision's Faster R-CNN reserves index 0 for background, so `num_classes=11` (10 bricks + background) and category ids starting from 1 line up naturally.

**Validation loss:** torchvision detection models only return a loss dict when called in `train()` mode; calling them in `eval()` mode returns predictions instead. To get a comparable validation loss, the model is briefly switched to `train()` for the loss computation and back to `eval()` for inference, both within the same evaluation step.

**No letterboxing:** Unlike EfficientDet/DETR, this pipeline doesn't pad images to a square canvas. torchvision's FPN handles variable aspect ratios internally via `min_size`/`max_size`, so predicted boxes come back in original image coordinates with no rescaling step needed.

**Early stopping:** Tracked via `epoch - best_epoch` rather than a separate counter. This makes checkpoint resumption trivial, since only `best_epoch` needs to be restored, not a running counter that could drift out of sync.

**Optimizer:** SGD with momentum, following torchvision's reference training recipe for Faster R-CNN, rather than AdamW used in the other four models.

## Project Structure

```
.
├── train.py                  # entry point
├── configs/
│   └── faster_rcnn.yaml      # all hyperparameters here
└── src/
    ├── config.py             # dataclasses loading the YAML
    ├── dataset.py            # LegoDataset, raw category_id labels
    ├── model.py               # fasterrcnn_resnet50_fpn + custom predictor head
    ├── evaluator.py           # COCO eval, train/eval mode switching for val loss
    ├── trainer.py             # Trainer, EarlyStopping, CheckpointManager, CsvLogger
    └── utils.py               # seed, collate_fn
```

## Setup

```bash
pip install torch torchvision pycocotools pillow pyyaml
```

Dataset structure expected:

```
.
├── annotations/
│   ├── instances_Train.json
│   └── instances_Validation.json
└── images/
    ├── Train/
    └── Validation/
```

## Training

```bash
python train.py
```

Resumes automatically from `checkpoint_rcnn.pth` if present. To start fresh, set `resume: false` in the config or delete the checkpoint.

Key config options in `configs/faster_rcnn.yaml`:

```yaml
training:
  batch_size: 4
  accumulation_steps: 4    # effective batch = 16
  epochs: 200
  learning_rate: 0.005
  momentum: 0.9
  patience: 50
```

## Environment

- WSL2 / Ubuntu 22.04
- CUDA 12.8 + cuDNN (deterministic mode)
- NVIDIA RTX 4060 8GB
- PyTorch with AMP
