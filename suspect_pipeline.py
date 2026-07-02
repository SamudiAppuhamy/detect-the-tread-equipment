"""
suspect_pipeline.py
--------------------
End-to-end pipeline with TWO classifiers running in parallel:

  CLASSIFIER A — Weapon Detection   (unchanged behaviour from v1)
  CLASSIFIER B — Equipment Detection (NEW)
    Reads equip_metadata.csv + equipment/train/images/, trains a second
    ResNet18 that recognises tactical / personal equipment worn by each
    tracked person (e.g. Helmet, Vest, Backpack, Mask, Gloves …).
    Model files saved as:
      equipment_classifier.pth
      equipment_class_names.json
    Delete those two files to force a retrain, same as the weapon model.

STEP 1 — AUTO-TRAIN BOTH MODELS (skipped individually if files exist)
STEP 2 — LIVE WEBCAM DETECTION
    Each tracked person gets a two-line label:
      Line 1 (weapon)    — "ID <n> | SUSPECT: <weapon> (<pct>%)"  RED
                          or "ID <n> | clear"                      GREEN
      Line 2 (equipment) — "Equip: <name> (<pct>%)"               YELLOW
                          or "Equip: none detected"                GREY

Directory layout expected
  weapon_detection/train/images/   ← weapon images (Handgun_1.jpg …)
  equipment/train/images/           ← equipment images (Helmet_1.jpg …)
  metadata.csv                      ← weapon metadata  (imagefile column)
  equip_metadata.csv                ← equipment metadata (imagefile column)

Install:
  pip install -U ultralytics torch torchvision opencv-python pillow pandas

Run:
  python suspect_pipeline.py

Press 'q' to quit.

CAVEAT: demo-grade pipeline. Quality depends on training image count.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from typing import Optional

import cv2
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import models, transforms
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# ── Global hyperparameters ──────────────────────────────────────────────────
# ---------------------------------------------------------------------------
IMG_SIZE    = 224
BATCH_SIZE  = 16
EPOCHS      = 15
LR          = 1e-4
CAMERA_INDEX     = 0
PERSON_CLASS_ID  = 0        # COCO class id for "person"
PADDING_RATIO    = 0.15     # extra margin around each person crop

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# ── ModelSpec  (one dataclass describes a whole classifier pipeline) ─────────
# ---------------------------------------------------------------------------
@dataclass
class ModelSpec:
    """All paths and thresholds that define ONE classifier."""
    name: str                    # human label, e.g. "Weapon" / "Equipment"
    data_root: str               # folder containing training images
    metadata_csv: str            # CSV with an 'imagefile' column
    weights_path: str            # where to save / load .pth
    class_names_json: str        # where to save / load class→idx mapping
    conf_threshold: float        # minimum confidence to show a positive hit
    display_color_hit: tuple     # BGR colour when above threshold
    display_color_miss: tuple    # BGR colour when below threshold
    label_prefix: str            # e.g. "SUSPECT" / "Equip"
    miss_label: str              # e.g. "clear"  / "none detected"

    # populated after training / loading
    idx_to_class: dict = field(default_factory=dict, init=False)
    clf: Optional[nn.Module]    = field(default=None, init=False)


# ---------------------------------------------------------------------------
# ── Predefined specs ─────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------
WEAPON_SPEC = ModelSpec(
    name              = "Weapon",
    data_root         = "weapon_detection/train/images",
    metadata_csv      = "metadata.csv",
    weights_path      = "weapon_classifier.pth",
    class_names_json  = "weapon_class_names.json",
    conf_threshold    = 0.40,
    display_color_hit = (0, 0, 255),      # red
    display_color_miss= (0, 200, 0),      # green
    label_prefix      = "SUSPECT",
    miss_label        = "clear",
)

EQUIP_SPEC = ModelSpec(
    name              = "Equipment",
    data_root         = "equipment/train/images",
    metadata_csv      = "equip_metadata.csv",
    weights_path      = "equipment_classifier.pth",
    class_names_json  = "equipment_class_names.json",
    conf_threshold    = 0.45,
    display_color_hit = (0, 215, 255),    # yellow
    display_color_miss= (160, 160, 160),  # grey
    label_prefix      = "Equip",
    miss_label        = "none detected",
)


# ===========================================================================
# ── STEP 1 — TRAINING ────────────────────────────────────────────────────────
# ===========================================================================

def _class_name_from_filename(filename: str) -> str:
    """
    Derives a class name from an image filename.

    Convention: <ClassName>_<number>.<ext>
    Examples:
        Handgun_1.jpeg        → "Handgun"
        Automatic Rifle_3.png → "Automatic Rifle"
        Helmet_07.jpg         → "Helmet"
    If no trailing _<digits> suffix is found the whole stem is used as-is.
    """
    stem = os.path.splitext(filename)[0]
    parts = stem.rsplit("_", 1)
    if len(parts) == 2 and parts[1].isdigit():
        return parts[0].strip()
    return stem.strip()


class ImageFolderCSV(Dataset):
    """Minimal dataset: reads (imagefile, class_name) from a DataFrame."""

    def __init__(
        self,
        df: pd.DataFrame,
        root: str,
        class_to_idx: dict[str, int],
        transform,
    ) -> None:
        self.df           = df.reset_index(drop=True)
        self.root         = root
        self.class_to_idx = class_to_idx
        self.transform    = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row   = self.df.iloc[idx]
        path  = os.path.join(self.root, row["imagefile"])
        image = Image.open(path).convert("RGB")
        image = self.transform(image)
        label = self.class_to_idx[row["class_name"]]
        return image, label


def _build_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    return train_tf, val_tf


def train_one_model(spec: ModelSpec) -> bool:
    """
    Trains a ResNet18 classifier for *spec* and saves weights + class map.
    Returns True on success, False if training cannot proceed.
    """
    tag = f"[{spec.name}]"

    if not os.path.isfile(spec.metadata_csv):
        print(f"{tag} STOP — metadata file not found: {spec.metadata_csv}")
        return False

    df = pd.read_csv(spec.metadata_csv)
    df.columns = [c.strip() for c in df.columns]

    # ── Derive class names from filenames ──────────────────────────────────
    df["class_name"] = df["imagefile"].apply(_class_name_from_filename)
    df["exists"]     = df["imagefile"].apply(
        lambda f: os.path.isfile(os.path.join(spec.data_root, f))
    )

    found   = df[df["exists"]]
    missing = df[~df["exists"]]

    print(f"\n{tag} Dataset summary")
    print(f"  CSV rows      : {len(df)}")
    print(f"  Images found  : {len(found)}")
    print(f"  Images missing: {len(missing)}")
    print(f"  Class counts (found only):\n"
          f"{found['class_name'].value_counts().to_string()}\n")

    usable_classes = sorted(found["class_name"].unique())
    if len(usable_classes) < 2:
        print(
            f"{tag} STOP — only {len(usable_classes)} class has images "
            f"({usable_classes}). Need ≥ 2 classes with real image files. "
            f"Add images to {spec.data_root}/ and re-run."
        )
        return False

    # ── Save class → index mapping ─────────────────────────────────────────
    class_to_idx = {name: i for i, name in enumerate(usable_classes)}
    idx_to_class = {str(i): name for name, i in class_to_idx.items()}
    with open(spec.class_names_json, "w", encoding="utf-8") as fh:
        json.dump(idx_to_class, fh, indent=2)

    # ── Build DataLoaders ─────────────────────────────────────────────────
    train_tf, val_tf = _build_transforms()
    full_ds   = ImageFolderCSV(found, spec.data_root, class_to_idx, train_tf)
    n_val     = max(1, int(0.2 * len(full_ds)))
    n_train   = len(full_ds) - n_val
    train_ds, val_ds = random_split(full_ds, [n_train, n_val])
    val_ds.dataset.transform = val_tf   # apply val transforms to val split

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=0, pin_memory=False)

    # ── Build model ───────────────────────────────────────────────────────
    model     = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc  = nn.Linear(model.fc.in_features, len(usable_classes))
    model     = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    print(f"{tag} Training on {DEVICE} | classes: {usable_classes}")
    for epoch in range(1, EPOCHS + 1):
        # ── train ──────────────────────────────────────────────────────
        model.train()
        run_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            out  = model(images)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            run_loss += loss.item() * images.size(0)
            correct  += (out.argmax(1) == labels).sum().item()
            total    += images.size(0)
        train_acc = correct / max(1, total)

        # ── validate ──────────────────────────────────────────────────
        model.eval()
        vc, vt = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                out  = model(images)
                vc  += (out.argmax(1) == labels).sum().item()
                vt  += images.size(0)
        val_acc = vc / max(1, vt)

        print(f"  Epoch {epoch:02d}/{EPOCHS} | "
              f"loss {run_loss/total:.4f} | "
              f"train_acc {train_acc:.3f} | "
              f"val_acc {val_acc:.3f}")

    torch.save(model.state_dict(), spec.weights_path)
    print(f"{tag} Saved weights → {spec.weights_path}")
    print(f"{tag} Saved class map → {spec.class_names_json}\n")
    return True


def ensure_model(spec: ModelSpec) -> bool:
    """
    Loads an existing model if both artefact files exist; trains otherwise.
    Always populates spec.clf and spec.idx_to_class on success.
    Returns True on success, False on failure.
    """
    tag = f"[{spec.name}]"
    have_both = (os.path.isfile(spec.weights_path) and
                 os.path.isfile(spec.class_names_json))

    if have_both:
        print(f"{tag} Found existing model files — skipping training.\n"
              f"  (Delete {spec.weights_path} + {spec.class_names_json} "
              f"to force retrain.)")
    else:
        print(f"{tag} No trained model found — training now …")
        if not train_one_model(spec):
            return False

    # ── Load weights ───────────────────────────────────────────────────────
    with open(spec.class_names_json, encoding="utf-8") as fh:
        raw = json.load(fh)
    idx_to_class = {int(k): v for k, v in raw.items()}
    num_classes  = len(idx_to_class)

    clf     = models.resnet18(weights=None)
    clf.fc  = nn.Linear(clf.fc.in_features, num_classes)
    try:
        state = torch.load(spec.weights_path, map_location=DEVICE)
        clf.load_state_dict(state)
    except RuntimeError as exc:
        print(f"\n{tag} ERROR: weights file does not match class map.\n"
              f"Fix: delete {spec.weights_path} and {spec.class_names_json}, "
              f"then re-run.\nDetail: {exc}")
        return False

    clf.to(DEVICE).eval()
    spec.clf          = clf
    spec.idx_to_class = idx_to_class
    print(f"{tag} Loaded {num_classes} class(es): "
          f"{sorted(idx_to_class.values())}\n")
    return True


# ===========================================================================
# ── STEP 2 — LIVE WEBCAM DETECTION ───────────────────────────────────────────
# ===========================================================================

_PREPROCESS = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


def classify_crop(
    spec: ModelSpec,
    bgr_crop: "cv2.Mat",
) -> tuple[str, float]:
    """
    Runs spec.clf on a single BGR crop.
    Returns (class_name, confidence_float).
    """
    rgb    = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
    tensor = _PREPROCESS(Image.fromarray(rgb)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(spec.clf(tensor), dim=1)[0]
        conf, idx = torch.max(probs, dim=0)
    return spec.idx_to_class[idx.item()], conf.item()


def best_prediction_over_crops(
    spec: ModelSpec,
    crops: list["cv2.Mat"],
) -> tuple[str, float]:
    """
    Classifies multiple crops (tight + padded) and returns the prediction
    with the highest confidence — gives the weapon/equipment at the edge
    of a bounding box a fair chance.
    """
    best_label, best_conf = spec.miss_label, 0.0
    for crop in crops:
        if crop is None or crop.size == 0:
            continue
        label, conf = classify_crop(spec, crop)
        if conf > best_conf:
            best_label, best_conf = label, conf
    return best_label, best_conf


def make_crops(
    frame: "cv2.Mat",
    x1: int, y1: int, x2: int, y2: int,
) -> list["cv2.Mat"]:
    """Returns [tight_crop, padded_crop] for a person bounding box."""
    h, w   = frame.shape[:2]
    pad_x  = int((x2 - x1) * PADDING_RATIO)
    pad_y  = int((y2 - y1) * PADDING_RATIO)
    tight  = frame[max(0, y1):y2,   max(0, x1):x2]
    padded = frame[max(0, y1 - pad_y):min(h, y2 + pad_y),
                   max(0, x1 - pad_x):min(w, x2 + pad_x)]
    return [tight, padded]


def draw_person_labels(
    frame: "cv2.Mat",
    x1: int, y1: int, x2: int, y2: int,
    track_id: int,
    weapon_label: str, weapon_conf: float,
    equip_label: str,  equip_conf: float,
    weapon_spec: ModelSpec,
    equip_spec: ModelSpec,
) -> bool:
    """
    Draws bounding box + two-line label for one tracked person.
    Returns True if the person was flagged as a weapon suspect.
    """
    # ── Weapon line ────────────────────────────────────────────────────────
    weapon_hit = weapon_conf >= weapon_spec.conf_threshold
    if weapon_hit:
        w_color = weapon_spec.display_color_hit
        w_text  = (f"ID {track_id} | {weapon_spec.label_prefix}: "
                   f"{weapon_label} ({weapon_conf*100:.0f}%)")
    else:
        w_color = weapon_spec.display_color_miss
        w_text  = f"ID {track_id} | {weapon_spec.miss_label}"

    # ── Equipment line ─────────────────────────────────────────────────────
    equip_hit = equip_conf >= equip_spec.conf_threshold
    if equip_hit:
        e_color = equip_spec.display_color_hit
        e_text  = (f"{equip_spec.label_prefix}: {equip_label} "
                   f"({equip_conf*100:.0f}%)")
    else:
        e_color = equip_spec.display_color_miss
        e_text  = f"{equip_spec.label_prefix}: {equip_spec.miss_label}"

    # ── Draw box ───────────────────────────────────────────────────────────
    box_color = w_color  # box colour follows weapon status
    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

    font       = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.58
    thickness  = 2
    line_gap   = 20   # pixels between the two text lines

    # Line 1 — weapon (above box)
    cv2.putText(frame, w_text,
                (x1, max(0, y1 - line_gap - 4)),
                font, font_scale, w_color, thickness)

    # Line 2 — equipment (just above box, below line 1)
    cv2.putText(frame, e_text,
                (x1, max(0, y1 - 4)),
                font, font_scale, e_color, thickness)

    return weapon_hit


def open_camera() -> cv2.VideoCapture:
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened() and sys.platform == "win32":
        cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    return cap


def run_live_detection(weapon_spec: ModelSpec, equip_spec: ModelSpec) -> None:
    yolo = YOLO("yolo11n.pt")  # auto-downloads nano model on first run

    cap = open_camera()
    if not cap.isOpened():
        print(f"Could not open camera at index {CAMERA_INDEX}.\n"
              "Try changing CAMERA_INDEX to 1, 2, … or free the camera "
              "in other apps.")
        return

    print("Camera open. Press 'q' to quit.\n")
    seen_ids: set[int] = set()

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Frame read failed — camera disconnected?")
            break

        results = yolo.track(
            frame,
            persist=True,           # same ID across frames
            classes=[PERSON_CLASS_ID],
            verbose=False,
        )[0]

        current_count = 0
        flagged_count = 0

        if results.boxes is not None and results.boxes.id is not None:
            boxes = results.boxes.xyxy.cpu().numpy()
            ids   = results.boxes.id.cpu().numpy().astype(int)

            for (x1, y1, x2, y2), track_id in zip(boxes, ids):
                x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
                current_count += 1
                seen_ids.add(track_id)

                crops = make_crops(frame, x1, y1, x2, y2)

                weapon_label, weapon_conf = best_prediction_over_crops(
                    weapon_spec, crops)
                equip_label, equip_conf  = best_prediction_over_crops(
                    equip_spec, crops)

                flagged = draw_person_labels(
                    frame,
                    x1, y1, x2, y2,
                    track_id,
                    weapon_label, weapon_conf,
                    equip_label,  equip_conf,
                    weapon_spec,  equip_spec,
                )
                if flagged:
                    flagged_count += 1

        # ── HUD ────────────────────────────────────────────────────────────
        hud_color = (0, 0, 255) if flagged_count else (0, 200, 0)
        cv2.putText(
            frame,
            (f"In frame: {current_count}  |  "
             f"Suspects: {flagged_count}  |  "
             f"Unique seen: {len(seen_ids)}"),
            (10, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            hud_color,
            2,
        )

        cv2.imshow("Suspect + Equipment Detection (live)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


# ===========================================================================
# ── MAIN ─────────────────────────────────────────────────────────────────────
# ===========================================================================
def main() -> None:
    print("=" * 60)
    print("  Suspect + Equipment Detection Pipeline")
    print("=" * 60)

    # ── Ensure both models are ready ───────────────────────────────────────
    weapon_ok = ensure_model(WEAPON_SPEC)
    equip_ok  = ensure_model(EQUIP_SPEC)

    if not weapon_ok:
        print("\n[STOP] Weapon model could not be prepared. "
              "Fix dataset issues above and re-run.")
        sys.exit(1)

    if not equip_ok:
        print("\n[WARN] Equipment model could not be prepared "
              "(missing equip_metadata.csv or too few classes).\n"
              "Equipment labels will show 'N/A'. "
              "Add equipment images + equip_metadata.csv to enable it.\n")
        # ── Graceful degradation: use a stub classifier ────────────────
        # We leave EQUIP_SPEC.clf = None and patch run_live_detection
        # to show "N/A" when clf is None.

    # ── Patch classify_crop to handle missing equipment model ─────────────
    global classify_crop
    original_classify = classify_crop

    def safe_classify(spec: ModelSpec, bgr_crop):
        if spec.clf is None:
            return "N/A", 0.0
        return original_classify(spec, bgr_crop)

    classify_crop = safe_classify

    run_live_detection(WEAPON_SPEC, EQUIP_SPEC)


if __name__ == "__main__":
    main()
