# Faster R-CNN Training Pipeline

## Overview

This repository contains a complete training and evaluation pipeline for object detection using Faster R-CNN with a ResNet-50 FPN backbone from Torchvision. The implementation targets COCO-format datasets and includes mixed precision training, gradient accumulation, checkpointing, and COCO-based evaluation.

The setup is intended for reproducible experiments and practical training workflows.

---

## Features

* Faster R-CNN (ResNet-50 FPN) from Torchvision
* COCO-format dataset support
* Automatic mixed precision (AMP)
* Gradient accumulation
* Cosine annealing learning rate scheduler
* Early stopping based on validation mAP
* Resume training from checkpoint
* COCO evaluation metrics (mAP, AR)
* CSV logging of training progress

---

## Project Structure

```
project_root/
│
├── annotations/
│   ├── instances_Train.json
│   └── instances_Validation.json
│
├── images/
│   ├── Train/
│   └── Validation/
│
├── faster_rcnn_best.pth
├── checkpoint_rcnn.pth
├── results_fasterrcnn.csv
└── train.py
```

---

## Requirements

Install dependencies before running:

```bash
pip install torch torchvision
pip install numpy pandas
pip install pillow
pip install pycocotools
```

---

## Dataset Format

The dataset must follow the COCO annotation format.

### Images

* Training images: `images/Train/`
* Validation images: `images/Validation/`

### Annotations

* Training annotations: `annotations/instances_Train.json`
* Validation annotations: `annotations/instances_Validation.json`

Each annotation file must include:

* `images`
* `annotations`
* `categories`

Bounding boxes are expected in COCO format: `[x, y, width, height]`.

---

## Data Processing

* Images are loaded using PIL and converted to tensors
* Bounding boxes are converted from COCO format to `[x_min, y_min, x_max, y_max]`
* No heavy augmentation is applied by default

---

## Configuration

Key parameters are defined at the top of the script:

* `NUM_EPOCHS` – total number of epochs
* `BATCH_SIZE` – batch size
* `ACCUMULATION_STEPS` – gradient accumulation steps
* `NUM_CLASSES` – number of object classes (including background)
* `PATIENCE` – early stopping patience
* `DEVICE` – training device (CPU/GPU)

Paths for datasets, checkpoints, and logs are also configured here.

---

## Training

Run training with:

```bash
python train.py
```

### Training Details

* Model initialized with pretrained weights (`fasterrcnn_resnet50_fpn`)
* Optimizer: SGD with momentum
* Scheduler: CosineAnnealingLR
* Mixed precision enabled when CUDA is available
* Gradient accumulation used to simulate larger batch sizes

---

## Evaluation

Evaluation is performed after each epoch using COCO metrics.

Metrics include:

* mAP (IoU 0.50:0.95)
* mAP (IoU 0.50)
* mAP (IoU 0.75)
* mAP for small, medium, and large objects
* Average Recall (AR)

Predictions are converted to COCO format before evaluation.

---

## Checkpointing

The training process saves:

* `faster_rcnn_best.pth` – best model based on mAP
* `checkpoint_rcnn.pth` – full training state

Training resumes automatically if a checkpoint is detected.

---

## Logging

Training progress is stored in:

```
results_fasterrcnn.csv
```

Each row includes:

* Epoch
* Training loss
* Validation loss
* Learning rate
* Training time
* COCO evaluation metrics

---

## Early Stopping

Training stops when validation mAP does not improve for a number of epochs defined by `PATIENCE`.

---

## Reproducibility

Random seeds are fixed for:

* Python
* NumPy
* PyTorch (CPU and CUDA)

This ensures consistent and reproducible results.

---

## Notes

* Validation loss is computed using the model in training mode for proper loss calculation
* Inference is performed in evaluation mode
* The pipeline handles images with no annotations

---

## License

No license is included by default. Add one if distribution is intended.

---

## Acknowledgments

* Faster R-CNN implementation via Torchvision
* COCO evaluation tools via `pycocotools`
