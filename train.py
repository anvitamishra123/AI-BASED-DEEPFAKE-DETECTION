"""
Training Script – DeepFake Detection CNN
=========================================
Dataset structure expected:
    dataset/
        train/
            real/   ← real face images
            fake/   ← deepfake images
        val/
            real/
            fake/

Run:
    python train.py
"""

import os
import copy
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model.cnn_model import build_model

# ── Config ─────────────────────────────────────────────────────────────────────
DATA_DIR    = "dataset"
SAVE_PATH   = "model/deepfake_model.pth"
BATCH_SIZE  = 32
EPOCHS      = 10
LR          = 1e-4
IMAGE_SIZE  = 224
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {DEVICE}")

# ── Transforms ─────────────────────────────────────────────────────────────────
data_transforms = {
    "train": transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ]),
    "val": transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ]),
}

# ── Dataset & DataLoader ───────────────────────────────────────────────────────
image_datasets = {
    phase: datasets.ImageFolder(
        root=os.path.join(DATA_DIR, phase),
        transform=data_transforms[phase],
    )
    for phase in ["train", "val"]
}

dataloaders = {
    phase: DataLoader(
        image_datasets[phase],
        batch_size=BATCH_SIZE,
        shuffle=(phase == "train"),
        num_workers=2,
        pin_memory=True,
    )
    for phase in ["train", "val"]
}

dataset_sizes = {phase: len(image_datasets[phase]) for phase in ["train", "val"]}
class_names   = image_datasets["train"].classes
print(f"Classes: {class_names}")
print(f"Train samples: {dataset_sizes['train']}  |  Val samples: {dataset_sizes['val']}")


# ── Training Loop ──────────────────────────────────────────────────────────────
def train_model(model, criterion, optimizer, scheduler, num_epochs=EPOCHS):
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc       = 0.0
    history        = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}  {'─'*40}")

        for phase in ["train", "val"]:
            model.train() if phase == "train" else model.eval()

            running_loss    = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(DEVICE)
                labels = labels.to(DEVICE)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                running_loss     += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            if phase == "train":
                scheduler.step()

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc  = running_corrects.double() / dataset_sizes[phase]

            history[f"{phase}_loss"].append(epoch_loss)
            history[f"{phase}_acc"].append(epoch_acc.item())

            print(f"  {phase.upper():5s}  Loss: {epoch_loss:.4f}  Acc: {epoch_acc:.4f}")

            if phase == "val" and epoch_acc > best_acc:
                best_acc       = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
                torch.save(best_model_wts, SAVE_PATH)
                print(f"  ✅ Best model saved → {SAVE_PATH}")

    print(f"\nTraining complete. Best Val Accuracy: {best_acc:.4f}")
    model.load_state_dict(best_model_wts)
    return model, history


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model     = build_model(pretrained=True).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    start = time.time()
    trained_model, history = train_model(model, criterion, optimizer, scheduler, EPOCHS)
    elapsed = time.time() - start
    print(f"\nTotal Training Time: {elapsed/60:.1f} minutes")
    print(f"Model saved to: {SAVE_PATH}")
