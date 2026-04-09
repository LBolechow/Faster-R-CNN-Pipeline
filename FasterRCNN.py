import torch
import torch.optim as optim
import json
import os
import pandas as pd
import time
import csv
import random
import numpy as np
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as F
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from PIL import Image
import warnings
from torch.cuda.amp import autocast, GradScaler
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

warnings.filterwarnings("ignore", category=UserWarning, module="pycocotools")

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

BASE_PATH = os.path.dirname(os.path.abspath(__file__))
ANNOTATIONS_DIR = os.path.join(BASE_PATH, 'annotations')
IMAGES_ROOT = os.path.join(BASE_PATH, 'images')
TRAIN_IMG_DIR = os.path.join(IMAGES_ROOT, 'Train')
VAL_IMG_DIR = os.path.join(IMAGES_ROOT, 'Validation')
TRAIN_JSON = os.path.join(ANNOTATIONS_DIR, 'instances_Train.json')
VAL_JSON = os.path.join(ANNOTATIONS_DIR, 'instances_Validation.json')
OUTPUT_MODEL_PATH = os.path.join(BASE_PATH, 'faster_rcnn_best.pth')
OUTPUT_CSV_PATH = os.path.join(BASE_PATH, 'results_fasterrcnn.csv')
NUM_EPOCHS = 200
BATCH_SIZE = 4
ACCUMULATION_STEPS = 4 
NUM_CLASSES = 11 
PATIENCE = 50
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

CSV_HEADERS = [
    "Epoch", "Train_Loss", "Val_Loss", "LR", "Train_Time_Sec",
    "mAP_0.50:0.95_All", "mAP_0.50_All", "mAP_0.75_All",
    "mAP_Small", "mAP_Medium", "mAP_Large",
    "AR_1", "AR_10", "AR_100", "AR_Small", "AR_Medium", "AR_Large"
]

class LegoDataset(torch.utils.data.Dataset):
    def __init__(self, root, ann_path):
        self.root = root
        self.coco = COCO(ann_path)
        self.ids = sorted(self.coco.imgs.keys())

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_id = self.ids[idx]
        img_info = self.coco.loadImgs(img_id)[0]
        img = Image.open(os.path.join(self.root, img_info['file_name'])).convert("RGB")
        anns = self.coco.loadAnns(self.coco.getAnnIds(imgIds=img_id))
        boxes, labels = [], []
        for a in anns:
            x, y, w, h = a['bbox']
            boxes.append([x, y, x + w, y + h])
            labels.append(a['category_id'])
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([img_id]),
            "iscrowd": torch.zeros(len(labels), dtype=torch.int64)
        }
        return F.to_tensor(img), target

def collate_fn(batch):
    return tuple(zip(*batch))

def get_model(num_classes):
    model = fasterrcnn_resnet50_fpn(weights="DEFAULT", min_size=480, max_size=640)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model

def train_model():
    train_ds = LegoDataset(TRAIN_IMG_DIR, TRAIN_JSON)
    val_ds = LegoDataset(VAL_IMG_DIR, VAL_JSON)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=4, collate_fn=collate_fn, pin_memory=True,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=4, collate_fn=collate_fn, pin_memory=True
    )
    model = get_model(NUM_CLASSES).to(DEVICE)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    scaler = GradScaler(enabled=torch.cuda.is_available())
    start_epoch = 0
    best_map = 0.0
    best_epoch = 0
    checkpoint_path = os.path.join(BASE_PATH, 'checkpoint_rcnn.pth')
    if os.path.exists(checkpoint_path):
        print(f"--- Wznawiam trening z: {checkpoint_path} ---")
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_map = checkpoint['best_map']
        best_epoch = checkpoint.get('best_epoch', start_epoch)
    if start_epoch == 0 or not os.path.exists(OUTPUT_CSV_PATH):
        with open(OUTPUT_CSV_PATH, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
            writer.writeheader()
    print(f"Start: {DEVICE} | Efektywny Batch: {BATCH_SIZE * ACCUMULATION_STEPS}")
    try:
        for epoch in range(start_epoch, NUM_EPOCHS):
            epoch_start_time = time.time()
            model.train()
            epoch_loss = 0.0
            optimizer.zero_grad()
            for i, (imgs, targets) in enumerate(train_loader):
                imgs = [img.to(DEVICE, non_blocking=True) for img in imgs]
                targets = [{k: v.to(DEVICE, non_blocking=True) for k, v in t.items()} for t in targets]
                with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                    losses = model(imgs, targets)
                    loss = sum(losses.values()) / ACCUMULATION_STEPS
                scaler.scale(loss).backward()
                if (i + 1) % ACCUMULATION_STEPS == 0 or (i + 1) == len(train_loader):
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                epoch_loss += loss.item() * ACCUMULATION_STEPS
            scheduler.step()
            train_time_sec = time.time() - epoch_start_time
            train_loss = epoch_loss / len(train_loader)
            current_lr = scheduler.get_last_lr()[0]
            should_eval = True
            stats = None
            val_loss_out = "N/A"
            if should_eval:
                print(f"\n--- Ewaluacja (Epoka {epoch+1}) ---")
                stats, v_loss = coco_eval_epoch(model, val_loader, val_ds.coco)
                val_loss_out = round(v_loss, 4)
                if stats[0] > best_map:
                    best_map = stats[0]
                    best_epoch = epoch
                    torch.save(model.state_dict(), OUTPUT_MODEL_PATH)
                    print(f"✔ Nowy rekord mAP! Zapisano model.")
            epochs_without_improvement = epoch - best_epoch
            m50_str = f"{stats[1]:.4f}" if stats is not None else "N/A"
            print(f"Epoch {epoch+1}/{NUM_EPOCHS} | Loss: {train_loss:.4f} | Val_Loss: {val_loss_out} | mAP50: {m50_str} | No improve: {epochs_without_improvement}/{PATIENCE} | Time: {train_time_sec:.2f}s")
            log_entry = {
                "Epoch": epoch + 1,
                "Train_Loss": round(train_loss, 4),
                "Val_Loss": val_loss_out,
                "LR": f"{current_lr:.6f}",
                "Train_Time_Sec": round(train_time_sec, 2),
                "mAP_0.50:0.95_All": round(stats[0], 4) if stats is not None else "N/A",
                "mAP_0.50_All": round(stats[1], 4) if stats is not None else "N/A",
                "mAP_0.75_All": round(stats[2], 4) if stats is not None else "N/A",
                "mAP_Small": round(stats[3], 4) if stats is not None else "N/A",
                "mAP_Medium": round(stats[4], 4) if stats is not None else "N/A",
                "mAP_Large": round(stats[5], 4) if stats is not None else "N/A",
                "AR_1": round(stats[6], 4) if stats is not None else "N/A",
                "AR_10": round(stats[7], 4) if stats is not None else "N/A",
                "AR_100": round(stats[8], 4) if stats is not None else "N/A",
                "AR_Small": round(stats[9], 4) if stats is not None else "N/A",
                "AR_Medium": round(stats[10], 4) if stats is not None else "N/A",
                "AR_Large": round(stats[11], 4) if stats is not None else "N/A"
            }
            with open(OUTPUT_CSV_PATH, 'a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
                writer.writerow(log_entry)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'best_map': best_map,
                'best_epoch': best_epoch
            }, checkpoint_path)
            if epoch - best_epoch >= PATIENCE:
                print(f"\n🛑 Early Stopping! Brak poprawy mAP przez {PATIENCE} epok. Koniec.")
                break
    except KeyboardInterrupt:
        print("\n🛑 Przerwano ręcznie. Stan zapisany.")

def coco_eval_epoch(model, loader, coco_gt):
    model.eval()
    results = []
    total_val_loss = 0.0
    with torch.no_grad():
        for imgs, targets in loader:
            imgs = [img.to(DEVICE, non_blocking=True) for img in imgs]
            targets_cuda = [{k: v.to(DEVICE, non_blocking=True) for k, v in t.items()} for t in targets]
            model.train()
            losses = model(imgs, targets_cuda)
            val_loss = sum(losses.values())
            total_val_loss += val_loss.item()
            model.eval()
            outputs = model(imgs)
            for out, tgt in zip(outputs, targets):
                img_id = tgt["image_id"].item()
                for box, score, label in zip(out["boxes"], out["scores"], out["labels"]):
                    x1, y1, x2, y2 = box.cpu().numpy()
                    results.append({
                        "image_id": img_id,
                        "category_id": int(label),
                        "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                        "score": float(score)
                    })
    avg_val_loss = total_val_loss / len(loader)
    if len(results) == 0:
        return [0.0] * 12, avg_val_loss
    coco_dt = coco_gt.loadRes(results)
    evaluator = COCOeval(coco_gt, coco_dt, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return evaluator.stats, avg_val_loss

if __name__ == "__main__":
    train_model()
