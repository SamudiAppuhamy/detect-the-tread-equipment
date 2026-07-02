"""
train_classifier.py
--------------------
Trains a weapon-image classifier from the dataset described by metadata.csv.

Dataset layout expected (matches your archive):
  weapon_detection/train/images/<ClassName>_<id>.<ext>
  metadata.csv with columns: imagefile,labelfile,target,train_id

Notes on the data you currently have:
  - metadata.csv lists 9 classes (target 0-8), but only the "Automatic Rifle"
    class images are actually present in the zip you uploaded.
  - This script automatically SKIPS rows whose image file is missing, and
    prints a summary of how many images per class were actually found.
  - If you only have 1 usable class, training a meaningful classifier is not
    possible (there's nothing to discriminate against). Add the missing
    images (named ClassName_id.ext, matching metadata.csv) into
    weapon_detection/train/images/ and re-run.

Output:
  weapon_classifier.pth   - trained model weights
  class_names.json        - index -> class name mapping (needed at inference)
"""

import os
import json
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATA_ROOT = r"C:\Users\colou\OneDrive\Desktop\archive\weapon_detection\train"
METADATA_CSV = "metadata.csv"
BATCH_SIZE = 16
EPOCHS = 15
LR = 1e-4
IMG_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# Build class-name lookup from the image filename prefix
# (filenames look like "Automatic Rifle_10.jpeg" -> class "Automatic Rifle")
# ---------------------------------------------------------------------------
def class_name_from_filename(filename: str) -> str:
    stem = os.path.splitext(filename)[0]
    # strip trailing _<number>
    parts = stem.rsplit("_", 1)
    return parts[0] if len(parts) == 2 and parts[1].isdigit() else stem


class WeaponDataset(Dataset):
    def __init__(self, df, root, class_to_idx, transform):
        self.df = df.reset_index(drop=True)
        self.root = root
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = os.path.join(self.root, row["imagefile"])
        image = Image.open(path).convert("RGB")
        image = self.transform(image)
        label = self.class_to_idx[row["class_name"]]
        return image, label


def main():
    df = pd.read_csv(METADATA_CSV)
    df.columns = [c.strip() for c in df.columns]

    # Derive class name per row from the filename (robust to target-id drift)
    df["class_name"] = df["imagefile"].apply(class_name_from_filename)

    # Keep only rows whose image file actually exists on disk
    df["exists"] = df["imagefile"].apply(lambda f: os.path.isfile(os.path.join(DATA_ROOT, f)))

    found = df[df["exists"]]
    missing = df[~df["exists"]]

    print("=== Dataset summary ===")
    print(f"Total rows in metadata.csv : {len(df)}")
    print(f"Images found on disk       : {len(found)}")
    print(f"Images missing on disk     : {len(missing)}")
    print("\nPer-class image counts (found only):")
    print(found["class_name"].value_counts())

    usable_classes = sorted(found["class_name"].unique())
    if len(usable_classes) < 2:
        print(
            "\n[STOP] Only "
            f"{len(usable_classes)} class has images present "
            f"({usable_classes}). A classifier needs at least 2 classes "
            "to learn anything meaningful. Add the missing class images "
            "to weapon_detection/train/images/ (named like "
            "'Handgun_1.jpeg', matching metadata.csv) and re-run this script."
        )
        return

    class_to_idx = {name: i for i, name in enumerate(usable_classes)}
    with open("class_names.json", "w") as f:
        json.dump({v: k for k, v in class_to_idx.items()}, f, indent=2)

    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    full_ds = WeaponDataset(found, DATA_ROOT, class_to_idx, train_tf)
    n_val = max(1, int(0.2 * len(full_ds)))
    n_train = len(full_ds) - n_val
    train_ds, val_ds = random_split(full_ds, [n_train, n_val])
    val_ds.dataset.transform = val_tf  # use eval transform for val subset

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    # Transfer learning on ResNet18
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(usable_classes))
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    print(f"\nTraining on {DEVICE} | classes: {usable_classes}")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += images.size(0)

        train_acc = correct / max(1, total)

        model.eval()
        v_correct, v_total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                v_correct += (outputs.argmax(1) == labels).sum().item()
                v_total += images.size(0)
        val_acc = v_correct / max(1, v_total)

        print(f"Epoch {epoch:02d}/{EPOCHS} | loss {running_loss/total:.4f} "
              f"| train_acc {train_acc:.3f} | val_acc {val_acc:.3f}")

    torch.save(model.state_dict(), "weapon_classifier.pth")
    print("\nSaved model to weapon_classifier.pth")
    print("Saved class mapping to class_names.json")


if __name__ == "__main__":
    main()