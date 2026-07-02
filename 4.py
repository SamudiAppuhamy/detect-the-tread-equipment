"""
suspect_pipeline.py
--------------------
ONE script that does everything end-to-end:

  STEP 1 - AUTO-TRAIN (only runs if needed)
    Reads metadata.csv + weapon_detection/train/images/, trains a weapon
    classifier (ResNet18 transfer learning), and saves:
      weapon_classifier.pth
      class_names.json
    If weapon_classifier.pth + class_names.json already exist, this step
    is SKIPPED automatically and the existing trained model is reused
    (delete those two files if you want to force retraining).

    NOTE on your current dataset: metadata.csv lists 9 weapon classes, but
    only "Automatic Rifle" has actual image files in
    weapon_detection/train/images/. Training needs 2+ classes with real
    images to learn anything meaningful. If only 1 class is found, this
    script prints what's missing and STOPS before opening the camera —
    add the missing class images (named like 'Handgun_1.jpeg', matching
    metadata.csv) and re-run.

  STEP 2 - LIVE WEBCAM DETECTION
    Opens your camera and, in real time:
      - Tracks every person with a PERSISTENT unique ID (same person keeps
        the same ID as they move across frames) using YOLO26.
      - Runs your trained weapon classifier on each tracked person's crop.
      - Labels each person:
          "ID <n> | SUSPECT: <weapon name> (<confidence>%)"  in RED, or
          "ID <n> | clear"                                    in GREEN
      - Shows a running count: people in frame, flagged as suspects, and
        total unique people seen this session.

Install:
  pip install -U ultralytics torch torchvision opencv-python pillow pandas

Run:
  python suspect_pipeline.py

Press 'q' to quit the camera window.

CAVEAT: this is a demo-grade pipeline, not a vetted security system.
Recognition quality depends entirely on how many real images per class you
trained on. Treat any "SUSPECT" label as a rough heuristic to look into,
never as proof of wrongdoing or grounds for action on its own.
"""

import os
import json
import sys
import pandas as pd
import cv2
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATA_ROOT = "weapon_detection/train/images"
METADATA_CSV = "metadata.csv"
CLASSIFIER_WEIGHTS = "weapon_classifier.pth"
CLASS_NAMES_JSON = "class_names.json"

IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 15
LR = 1e-4

WEAPON_CONF_THRESHOLD = 0.65  # tune after seeing real predictions
CAMERA_INDEX = 0
PERSON_CLASS_ID = 0  # "person" class id in COCO

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ===========================================================================
# STEP 1 — TRAINING (skipped automatically if a trained model already exists)
# ===========================================================================
def class_name_from_filename(filename: str) -> str:
    stem = os.path.splitext(filename)[0]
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


def train_model():
    """Trains the weapon classifier from metadata.csv. Returns True on
    success (files saved), False if training could not proceed."""
    if not os.path.isfile(METADATA_CSV):
        print(f"[STOP] Could not find {METADATA_CSV} in the current folder.")
        return False

    df = pd.read_csv(METADATA_CSV)
    df.columns = [c.strip() for c in df.columns]
    df["class_name"] = df["imagefile"].apply(class_name_from_filename)
    df["exists"] = df["imagefile"].apply(
        lambda f: os.path.isfile(os.path.join(DATA_ROOT, f)))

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
            f"\n[STOP] Only {len(usable_classes)} class has images present "
            f"({usable_classes}). A classifier needs at least 2 classes to "
            "learn anything meaningful. Add the missing class images to "
            f"{DATA_ROOT}/ (named like 'Handgun_1.jpeg', matching "
            "metadata.csv) and re-run this script."
        )
        return False

    class_to_idx = {name: i for i, name in enumerate(usable_classes)}
    with open(CLASS_NAMES_JSON, "w") as f:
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
    val_ds.dataset.transform = val_tf

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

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

    torch.save(model.state_dict(), CLASSIFIER_WEIGHTS)
    print(f"\nSaved model to {CLASSIFIER_WEIGHTS}")
    print(f"Saved class mapping to {CLASS_NAMES_JSON}")
    return True


def ensure_trained_model():
    """Skips training if a model already exists; otherwise trains it."""
    have_both = os.path.isfile(
        CLASSIFIER_WEIGHTS) and os.path.isfile(CLASS_NAMES_JSON)
    if have_both:
        print(f"Found existing trained model ({CLASSIFIER_WEIGHTS}, "
              f"{CLASS_NAMES_JSON}) — skipping training.\n"
              "(Delete those two files if you want to force retraining.)")
        return True
    print("No trained model found yet — training now...\n")
    return train_model()


# ===========================================================================
# STEP 2 — LIVE WEBCAM DETECTION
# ===========================================================================
def load_classifier():
    with open(CLASS_NAMES_JSON) as f:
        idx_to_class = {int(k): v for k, v in json.load(f).items()}
    num_classes = len(idx_to_class)

    clf = models.resnet18(weights=None)
    clf.fc = nn.Linear(clf.fc.in_features, num_classes)
    clf.load_state_dict(torch.load(CLASSIFIER_WEIGHTS, map_location=DEVICE))
    clf.to(DEVICE).eval()
    return clf, idx_to_class


def make_preprocess():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def classify_crop(clf, idx_to_class, preprocess, bgr_crop):
    rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    tensor = preprocess(pil_img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = clf(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        conf, pred_idx = torch.max(probs, dim=0)
    return idx_to_class[pred_idx.item()], conf.item()


def run_live_detection():
    clf, idx_to_class = load_classifier()
    preprocess = make_preprocess()
    yolo = YOLO("yolo26n.pt")  # auto-downloads on first run

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Could not open camera. Try a different CAMERA_INDEX.")
        return

    print("\nCamera open. Press 'q' to quit.")
    seen_ids = set()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # persist=True keeps tracker state between frames, so each person
        # keeps the SAME ID as long as they're visible/tracked.
        results = yolo.track(
            frame, persist=True, classes=[PERSON_CLASS_ID], verbose=False
        )[0]

        current_count = 0
        flagged_count = 0

        if results.boxes is not None and results.boxes.id is not None:
            boxes = results.boxes.xyxy.cpu().numpy()
            ids = results.boxes.id.cpu().numpy().astype(int)

            for (x1, y1, x2, y2), track_id in zip(boxes, ids):
                x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
                current_count += 1
                seen_ids.add(track_id)

                crop = frame[max(0, y1):y2, max(0, x1):x2]
                if crop.size == 0:
                    continue
                weapon_label, weapon_conf = classify_crop(
                    clf, idx_to_class, preprocess, crop)

                if weapon_conf >= WEAPON_CONF_THRESHOLD:
                    flagged_count += 1
                    color = (0, 0, 255)  # red
                    text = f"ID {track_id} | SUSPECT: {weapon_label} ({weapon_conf*100:.0f}%)"
                else:
                    color = (0, 200, 0)  # green
                    text = f"ID {track_id} | clear"

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, text, (x1, max(0, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.putText(
            frame,
            f"In frame: {current_count}  |  Suspects: {flagged_count}  |  "
            f"Unique seen total: {len(seen_ids)}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255) if flagged_count else (0, 200, 0),
            2,
        )

        cv2.imshow("Suspect Detection (live)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


# ===========================================================================
# MAIN
# ===========================================================================
def main():
    if not ensure_trained_model():
        print("\nStopping before opening the camera — fix the dataset issue "
              "above and run this script again.")
        sys.exit(1)
    run_live_detection()


if __name__ == "__main__":
    main()
