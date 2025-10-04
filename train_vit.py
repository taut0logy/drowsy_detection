#!/usr/bin/env python3
"""
train_vit.py

Train / fine-tune a ViT model for binary eye-state classification (open vs closed).

Usage example:
python train_vit.py --data_dir ./data/MRL --output_dir ./outputs/vit_run --batch_size 32 --epochs 30

Expected directory structure (data_dir):
data_dir/
  train/
    open/*.jpg
    closed/*.jpg
  val/
    open/*.jpg
    closed/*.jpg

This script:
 - builds dataset loaders with albumentations transforms
 - loads pretrained ViT via transformers (google/vit-base-patch16-224)
 - trains with AdamW, lr=5e-5, batch_size default 32
 - supports early stopping and checkpoint saving
"""

import os
import argparse
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

import albumentations as A
from albumentations.pytorch import ToTensorV2

from transformers import ViTForImageClassification, ViTFeatureExtractor, AdamW, get_linear_schedule_with_warmup

# ---------------------------
# Utilities
# ---------------------------
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class EyeDataset(Dataset):
    """
    Simple dataset that expects structure:
    root/train/open/*.jpg
    root/train/closed/*.jpg
    root/val/...
    """
    def __init__(self, root_dir, split="train", transforms=None):
        self.transforms = transforms
        self.samples = []
        self.root_dir = Path(root_dir) / split
        for label_name, label_value in [("open", 0), ("closed", 1)]:
            dir_path = Path(self.root_dir) / label_name
            if not dir_path.exists():
                continue
            for p in dir_path.glob("*"):
                if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]:
                    self.samples.append((str(p), label_value))
        # shuffle for randomness
        random.shuffle(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = np.array(Image.open(path).convert("RGB"))
        if self.transforms:
            augmented = self.transforms(image=img)
            img = augmented["image"]
        return img, label

def make_transforms(img_size=224):
    train_transforms = A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=10, p=0.5),
        A.RandomBrightnessContrast(p=0.5),
        A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
        ToTensorV2()
    ])
    val_transforms = A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
        ToTensorV2()
    ])
    return train_transforms, val_transforms

def compute_metrics_all(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "confusion_matrix": cm}

# ---------------------------
# Training loop
# ---------------------------
def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None):
    model.train()
    running_loss = 0.0
    y_true_all = []
    y_pred_all = []
    loop = tqdm(loader, desc="Train", leave=False)
    for imgs, labels in loop:
        imgs = imgs.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=(scaler is not None)):
            outputs = model(pixel_values=imgs)  # transformers ViT returns object with logits
            logits = outputs.logits
            loss = criterion(logits, labels)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        running_loss += loss.item() * imgs.size(0)
        preds = torch.argmax(logits, dim=1).detach().cpu().numpy()
        y_pred_all.extend(preds.tolist())
        y_true_all.extend(labels.detach().cpu().numpy().tolist())
    epoch_loss = running_loss / len(loader.dataset)
    metrics = compute_metrics_all(y_true_all, y_pred_all)
    return epoch_loss, metrics

def eval_one_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    y_true_all = []
    y_pred_all = []
    with torch.no_grad():
        loop = tqdm(loader, desc="Val", leave=False)
        for imgs, labels in loop:
            imgs = imgs.to(device)
            labels = labels.to(device)
            outputs = model(pixel_values=imgs)
            logits = outputs.logits
            loss = criterion(logits, labels)
            running_loss += loss.item() * imgs.size(0)
            preds = torch.argmax(logits, dim=1).detach().cpu().numpy()
            y_pred_all.extend(preds.tolist())
            y_true_all.extend(labels.detach().cpu().numpy().tolist())
    epoch_loss = running_loss / len(loader.dataset)
    metrics = compute_metrics_all(y_true_all, y_pred_all)
    return epoch_loss, metrics

# ---------------------------
# Main entry
# ---------------------------
def main():
    parser = argparse.ArgumentParser(description="Train ViT for eye open/closed")
    parser.add_argument("--data_dir", type=str, required=True, help="data root with train/val folders")
    parser.add_argument("--output_dir", type=str, default="./outputs/vit", help="save checkpoints & logs")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--mixed_precision", action="store_true", help="use amp")
    parser.add_argument("--patience", type=int, default=5, help="early stopping patience")
    parser.add_argument("--save_every", type=int, default=1, help="save checkpoint every N epochs")
    parser.add_argument("--pretrained_model", type=str, default="google/vit-base-patch16-224")
    args = parser.parse_args()

    seed_everything(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    train_tf, val_tf = make_transforms(args.img_size)

    train_dataset = EyeDataset(args.data_dir, split="train", transforms=train_tf)
    val_dataset = EyeDataset(args.data_dir, split="val", transforms=val_tf)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    device = torch.device(args.device)
    print(f"Using device: {device}")

    # Load ViT model (binary classification)
    model = ViTForImageClassification.from_pretrained(args.pretrained_model, num_labels=2)
    model.to(device)

    # Loss & optimizer & scheduler
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

    scaler = torch.cuda.amp.GradScaler() if args.mixed_precision and device.type == "cuda" else None

    best_val = None
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        print(f"Epoch {epoch}/{args.epochs}")
        train_loss, train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
        print(f" Train loss: {train_loss:.4f} Acc: {train_metrics['accuracy']:.4f} F1: {train_metrics['f1']:.4f}")
        val_loss, val_metrics = eval_one_epoch(model, val_loader, criterion, device)
        print(f" Val   loss: {val_loss:.4f} Acc: {val_metrics['accuracy']:.4f} F1: {val_metrics['f1']:.4f}")
        # step scheduler
        scheduler.step()

        # Save checkpoint
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "val_acc": val_metrics["accuracy"]
        }
        ckpt_path = os.path.join(args.output_dir, f"checkpoint_epoch{epoch}.pt")
        torch.save(checkpoint, ckpt_path)
        print(f" Saved checkpoint: {ckpt_path}")

        # Early stopping by val_loss (min)
        if best_val is None or val_metrics["f1"] > best_val:
            best_val = val_metrics["f1"]
            best_path = os.path.join(args.output_dir, "best_model.pt")
            torch.save(checkpoint, best_path)
            print(f" New best model saved to {best_path}")
            no_improve = 0
        else:
            no_improve += 1
            print(f" No improvement count: {no_improve}/{args.patience}")
            if no_improve >= args.patience:
                print("Early stopping triggered.")
                break

    print("Training complete.")
    # Optionally, export a TorchScript traced model for faster inference
    # We provide an example block but leave it disabled by default
    try:
        print("Trying to export TorchScript (this may require a sample batch).")
        model.eval()
        sample = torch.randn(1, 3, args.img_size, args.img_size).to(device)
        traced = torch.jit.trace(model, sample, strict=False)
        ts_path = os.path.join(args.output_dir, "model_traced.pt")
        torch.jit.save(traced, ts_path)
        print(f"TorchScript model saved: {ts_path}")
    except Exception as e:
        print("TorchScript export failed:", e)

if __name__ == "__main__":
    main()
