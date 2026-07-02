"""
webcam_detect.py
-----------------
Opens your webcam and runs LIVE detection in one of two modes:

  MODE A - Full mode (weapon classifier trained):
    1. YOLO26n (Ultralytics, pretrained on COCO) detects & boxes every
       "person" in frame. No training needed for this; "person" is already
       a class YOLO knows out of the box.
    2. Your fine-tuned classifier (weapon_classifier.pth, from
       train_classifier.py) checks the frame and each person crop for a
       weapon signal. Persons near a weapon signal are boxed RED and
       labeled "SUSPECT: <weapon class> (<conf>%)". Others are boxed GREEN
       and labeled "Person".

  MODE B - Person-only mode (fallback, runs immediately, no training needed):
    If weapon_classifier.pth / class_names.json don't exist yet (i.e. you
    haven't finished training on 2+ weapon classes), this script does NOT
    crash or stop. It automatically falls back to live person detection
    only — every person is boxed GREEN and labeled "Person", with no
    weapon/SUSPECT labeling. A note is printed at startup telling you this
    and how to enable Mode A.

Requires: pip install -U ultralytics torch torchvision opencv-python pillow

Run:
  python webcam_detect.py

Press 'q' to quit the window.

IMPORTANT CAVEAT:
  This is a demo-grade pipeline, not a vetted security system. Even in
  Mode A, with very few training images the weapon classifier will not be
  reliable. Treat any "SUSPECT" label as a rough heuristic, never as
  grounds for action on its own.
"""

import json
import os
import sys
import cv2
import torch
import numpy as np
from PIL import Image
from torchvision import transforms, models
from torch import nn
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
CLASSIFIER_WEIGHTS = "weapon_classifier.pth"
CLASS_NAMES_JSON = "class_names.json"
IMG_SIZE = 224
WEAPON_CONF_THRESHOLD = 0.65   # tune this after you see real predictions
CAMERA_INDEX = 0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# Check whether the trained weapon classifier is available.
# If NOT, we don't stop — we just run in PERSON-DETECTION-ONLY mode, which
# needs no training at all (YOLO26 already knows "person" out of the box).
# Weapon/"SUSPECT" labeling switches on automatically once both files exist.
# ---------------------------------------------------------------------------
missing = [f for f in (CLASSIFIER_WEIGHTS, CLASS_NAMES_JSON) if not os.path.isfile(f)]
CLASSIFIER_AVAILABLE = len(missing) == 0

if not CLASSIFIER_AVAILABLE:
    print("=" * 70)
    print("NOTE: weapon classifier not found:", ", ".join(missing))
    print("Running in PERSON-DETECTION-ONLY mode (live, no weapon labels).")
    print()
    print("To enable weapon/SUSPECT detection, first run:")
    print("    python train_classifier.py")
    print("(needs 2+ weapon classes with real images in")
    print(" weapon_detection/train/images/ — see metadata.csv)")
    print("=" * 70)

# ---------------------------------------------------------------------------
# Load weapon classifier (only if available)
# ---------------------------------------------------------------------------
if CLASSIFIER_AVAILABLE:
    with open(CLASS_NAMES_JSON) as f:
        idx_to_class = {int(k): v for k, v in json.load(f).items()}
    num_classes = len(idx_to_class)

if CLASSIFIER_AVAILABLE:
    clf = models.resnet18(weights=None)
    clf.fc = nn.Linear(clf.fc.in_features, num_classes)
    clf.load_state_dict(torch.load(CLASSIFIER_WEIGHTS, map_location=DEVICE))
    clf.to(DEVICE).eval()

    preprocess = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def classify_crop(bgr_crop):
    """Run the weapon classifier on a single BGR numpy crop. Returns (label, conf).
    Returns (None, 0.0) if no classifier is loaded (person-only mode)."""
    if not CLASSIFIER_AVAILABLE:
        return None, 0.0
    rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    tensor = preprocess(pil_img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = clf(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        conf, pred_idx = torch.max(probs, dim=0)
    return idx_to_class[pred_idx.item()], conf.item()


def boxes_overlap(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    return not (ax2 < bx1 or bx2 < ax1 or ay2 < by1 or by2 < ay1)


# ---------------------------------------------------------------------------
# Load YOLO26 person detector (pretrained, no extra training needed)
# ---------------------------------------------------------------------------
yolo = YOLO("yolo26n.pt")  # auto-downloads on first run
PERSON_CLASS_ID = 0  # "person" class id in COCO

def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Could not open camera. Try a different CAMERA_INDEX.")
        return

    print("Press 'q' to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        results = yolo(frame, verbose=False)[0]
        person_boxes = []
        for box in results.boxes:
            if int(box.cls[0]) == PERSON_CLASS_ID:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                person_boxes.append((x1, y1, x2, y2))

        # Run weapon classifier on the whole frame once (cheap, global signal)
        # — only if a trained classifier is actually loaded.
        flagged_person_idxs = set()
        person_labels = {}

        if CLASSIFIER_AVAILABLE:
            whole_label, whole_conf = classify_crop(frame)
            frame_flagged = whole_conf >= WEAPON_CONF_THRESHOLD

            # Also check each person's crop individually for a localized signal
            for i, (x1, y1, x2, y2) in enumerate(person_boxes):
                crop = frame[max(0, y1):y2, max(0, x1):x2]
                if crop.size == 0:
                    continue
                label, conf = classify_crop(crop)
                person_labels[i] = (label, conf)
                if conf >= WEAPON_CONF_THRESHOLD:
                    flagged_person_idxs.add(i)

            # If the whole-frame check fired but no individual crop did,
            # flag the nearest/largest person as a fallback so something is drawn.
            if frame_flagged and not flagged_person_idxs and person_boxes:
                largest_idx = max(
                    range(len(person_boxes)),
                    key=lambda i: (person_boxes[i][2] - person_boxes[i][0])
                    * (person_boxes[i][3] - person_boxes[i][1]),
                )
                flagged_person_idxs.add(largest_idx)
                person_labels[largest_idx] = (whole_label, whole_conf)

        for i, (x1, y1, x2, y2) in enumerate(person_boxes):
            if i in flagged_person_idxs:
                label, conf = person_labels.get(i, (whole_label, whole_conf))
                color = (0, 0, 255)  # red
                text = f"SUSPECT: {label} ({conf*100:.0f}%)"
            else:
                color = (0, 200, 0)  # green
                text = "Person"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, text, (x1, max(0, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        title = "Weapon / Suspect Detection (live)" if CLASSIFIER_AVAILABLE else "Person Detection (live) - weapon classifier not loaded"
        cv2.imshow(title, frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()