# LEGO Brick Detection with Faster R-CNN

This repository contains the **Faster R-CNN (ResNet-50 FPN) training pipeline** developed as part of a master's thesis comparing CNN-based and Transformer-based approaches to object detection. The detector is built on `torchvision`; the repository implements the data-loading, training, checkpointing and COCO-format evaluation workflow around it.

## The Model

Faster R-CNN is a **two-stage object detector**. Its Region Proposal Network (RPN) generates candidate regions, which are then classified and refined by the second stage. It was included as a well-established reference architecture alongside newer detectors.

In this experiment, Faster R-CNN achieved the **lowest mAP@50–95 on both the validation and the more challenging test set** among the five evaluated models. Its average test inference time was **33.1 ms/image**: slower than YOLOv8s, RT-DETR-L and EfficientDet D1, but faster than Deformable DETR. These findings describe this dataset, model configuration and hardware—not a general limitation of all two-stage detectors.

## The Study

Five models were compared using a custom synthetic LEGO dataset:

- **CNN-based:** Faster R-CNN (ResNet-50 FPN), EfficientDet D1, YOLOv8s
- **Transformer-based / hybrid:** RT-DETR-L, Deformable DETR

The experiments used the same dataset-size variants and hardware (**NVIDIA RTX 4060, 8 GB VRAM**), with an effective batch size of 16. Model-specific training configurations differed: this Faster R-CNN implementation used **SGD with momentum**, while other pipelines used their own configurations. Results should therefore be interpreted as a comparison of the tested model implementations, not a controlled isolation of architecture alone.

## Dataset

The full dataset consists of **600 synthetic images** generated using **BrickLink Studio 2.0**, annotated in **CVAT** and exported in COCO format. Each image contains one instance of each of 10 brick classes, for **6,000 annotated instances** in total. Image resolution: **640 × 480 px**.

**Geometrically similar classes:** `2x2`, `2x3`, `1x1`, `1x2`, `1x3`, `2x2corner`, `1x1round`, `1x1curved`

**More distinctive shapes:** `2x2roundtile`, `panel1x2x1`

The scenes vary in object position, orientation, color, camera angle, background, illumination and simulated surface wear.

Four dataset-size variants were evaluated: **100 / 200 / 400 / 600 images**, each with an **80% training / 10% validation / 10% test** split. Accordingly, the full 600-image variant contains **480 training, 60 validation and 60 test images**. The test images were held out and designed to be more challenging than the training and validation scenes.

## Results

The following numbers are for models trained on the **600-image dataset variant**. Training time refers to the full run up to stopping, not the time for a 100-image experiment.

### Validation (600-image variant; best checkpoint)

| Model | mAP@50 | mAP@50–95 | Training time |
|---|---:|---:|---:|
| RT-DETR-L | 0.9460 | **0.8845** | 5,116.63 s |
| YOLOv8s | 0.9487 | 0.8733 | **564.27 s** |
| EfficientDet D1 | **0.9511** | 0.8482 | 1,217.50 s |
| Deformable DETR | 0.9234 | 0.8153 | 12,944.40 s |
| **Faster R-CNN** | 0.8911 | 0.7668 | 1,507.90 s |

### Held-out test (60 harder images from the 600-image variant)

| Model | mAP@50 | mAP@50–95 | Inference (ms/image) |
|---|---:|---:|---:|
| RT-DETR-L | **0.7170** | **0.6530** | 21.2 |
| YOLOv8s | 0.6900 | 0.6070 | **8.8** |
| Deformable DETR | 0.6642 | 0.5658 | 79.2 |
| EfficientDet D1 | 0.6553 | 0.5548 | 29.7 |
| **Faster R-CNN** | 0.5560 | 0.4456 | 33.1 |

**Interpretation:** Faster R-CNN ranked last by test mAP@50–95 in the selected configuration. The lower accuracy on the harder test set may reflect both the change in scene difficulty and model/training limitations; the experiment does **not** isolate architectural design as the sole cause. The study also included qualitative checks involving overlapping objects, altered visual properties and unfamiliar brick types.

## Key Implementation Notes

**Model and detection head:** `torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")` with a replacement `FastRCNNPredictor` for **11 classes** (10 LEGO classes and background). The model is configured with `min_size=480` and `max_size=640`.

**Class indexing:** The dataset uses COCO `category_id` values directly. This works with `torchvision` Faster R-CNN because class index `0` is reserved for background, **provided the 10 foreground IDs are contiguous from 1 to 10**.

**Bounding boxes:** Dataset COCO boxes `[x, y, width, height]` are converted into the `[x1, y1, x2, y2]` representation expected by `torchvision`. During COCO evaluation, the predictions are converted back to `[x, y, width, height]`. Predicted boxes are returned in the original input image coordinates; no custom letterboxing or box-rescaling step is used in this pipeline.

**Validation loss:** In `torchvision` detection models, a forward pass in `train()` mode returns a loss dictionary, while `eval()` returns detections. The evaluator temporarily sets `train()` while calculating loss under `torch.no_grad()`, then switches back to `eval()` to collect predictions for COCOeval. Note that this temporary mode switch is not identical to a pure evaluation-mode loss, because training behavior can differ in some layers.

**Training and checkpointing:** SGD with momentum, `CosineAnnealingLR`, CUDA AMP, and gradient accumulation. The early stopping mechanism checks `current_epoch - best_epoch` against the patience threshold. Full checkpoints store the model, optimizer, scheduler, AMP scaler and best-validation tracking state, enabling resumption.

## Project Structure

```text
.
├── train.py                    # entry point; data loaders, model, optimizer, scheduler
├── configs/
│   └── faster_rcnn.yaml        # configuration and file paths
└── src/
    ├── config.py               # YAML parsing and dataclasses
    ├── dataset.py              # COCO dataset and bounding-box conversion
    ├── model.py                # Faster R-CNN and replacement predictor head
    ├── evaluator.py            # validation loss and COCO evaluation
    ├── trainer.py              # training, early stopping, checkpoints and CSV logging
    └── utils.py                # random seeds, collate function, utilities
```

## Setup

Install dependencies:

```bash
pip install torch torchvision pycocotools pillow pyyaml numpy
```

Expected dataset layout:

```text
.
├── annotations/
│   ├── instances_Train.json
│   └── instances_Validation.json
└── images/
    ├── Train/
    └── Validation/
```

The dataset files are not included in this repository. The held-out test set is evaluated separately from this training entry point.

## Training

```bash
python train.py
```

By default, training resumes from `checkpoint_rcnn.pth` if the file exists and `resume: true` is set. To start a fresh run, set `resume: false` in the YAML configuration or remove the checkpoint.

Selected options from `configs/faster_rcnn.yaml`:

```yaml
model:
  backbone: fasterrcnn_resnet50_fpn
  num_classes: 11
  min_size: 480
  max_size: 640

training:
  batch_size: 4
  accumulation_steps: 4  # nominal effective batch size: 16
  epochs: 200
  learning_rate: 0.005
  momentum: 0.9
  weight_decay: 0.0005
  patience: 50
  seed: 42
  resume: true
```

**Training features:**

- SGD with momentum and `CosineAnnealingLR`
- Automatic mixed precision on CUDA
- Gradient accumulation to reduce peak memory use
- Early stopping based on validation mAP@50–95
- Best-model weights saved to `faster_rcnn_best.pth`
- Resumable checkpoint saved to `checkpoint_rcnn.pth`
- Per-epoch CSV logging, including loss, learning rate and COCO metrics
- Reproducibility seed and deterministic cuDNN configuration

## Environment

- WSL2 / Ubuntu 22.04
- NVIDIA RTX 4060 (8 GB VRAM)
- PyTorch / torchvision with CUDA and AMP

## Other Models from the Study

EfficientDet D1, YOLOv8s, RT-DETR-L and Deformable DETR were evaluated separately as part of the same thesis. Their pipelines are not included in this repository.
