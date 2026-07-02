"""
equipment_detect.py
--------------------
Live webcam recognition combining:

  1. YOLO26 tracker -> detects every person AND gives each one a PERSISTENT
     unique ID that stays the same as they move across frames.
  2. Your trained equipment/weapon classifier (weapon_classifier.pth +
     class_names.json, produced by train_classifier.py) -> checks each
     person's crop and reports which equipment/weapon class (if any) it
     recognizes near them, with a confidence score.

Each person is labeled:
    ID <n> | <equipment class> (<confidence>%)   -- if equipment recognized
    ID <n> | clear                                -- if nothing recognized

REQUIRES train_classifier.py to have finished successfully first (needs 2+
weapon classes with real images in weapon_detection/train/images/). If the
trained files are missing, this script stops with instructions instead of
crashing partway through.

Install:
  pip install -U ultralytics torch torchvision opencv-python pillow

Run:
  python equipment_detect.py

Press 'q' to quit the window.

CAVEAT: this is a demo pipeline. Recognition quality depends entirely on
how many real images per class you trained on. Treat any equipment label
as a rough signal, not a verified fact about what someone is carrying.
"""

import json
import os
import sys
import cv2
import torch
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
EQUIPMENT_CONF_THRESHOLD = 0.65  # tune after seeing real predictions
CAMERA_INDEX = 0
PERSON_CLASS_ID = 0  # "person" class id in COCO
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# Require the trained classifier — this script's whole point is recognizing
# equipment, so unlike person_detect.py, we stop here with clear guidance
# rather than silently doing less.
# ---------------------------------------------------------------------------
missing = [f for f in (CLASSIFIER_WEIGHTS, CLASS_NAMES_JSON)
           if not os.path.isfile(f)]
if missing:
    print("=" * 70)
    print("ERROR: required file(s) not found:", ", ".join(missing))
    print()
    print("Run training first:")
    print("    python train_classifier.py")
    print()
    print("It needs 2+ equipment/weapon classes with real images in")
    print("weapon_detection/train/images/, named like 'Handgun_1.jpeg'")
    print("to match metadata.csv. Add the missing class images, then")
    print("re-run train_classifier.py before this script.")
    print("=" * 70)
    sys.exit(1)

with open(CLASS_NAMES_JSON) as f:
    idx_to_class = {int(k): v for k, v in json.load(f).items()}
num_classes = len(idx_to_class)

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
    """Run the equipment classifier on a BGR numpy crop. Returns (label, conf)."""
    rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    tensor = preprocess(pil_img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = clf(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        conf, pred_idx = torch.max(probs, dim=0)
    return idx_to_class[pred_idx.item()], conf.item()


yolo = YOLO("yolo26n.pt")  # auto-downloads on first run


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Could not open camera. Try a different CAMERA_INDEX.")
        return

    print("Press 'q' to quit.")
    seen_ids = set()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # persist=True keeps tracker state between frames so each person
        # keeps the same ID as long as they're tracked.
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
                equip_label, equip_conf = classify_crop(crop)

                if equip_conf >= EQUIPMENT_CONF_THRESHOLD:
                    flagged_count += 1
                    color = (0, 0, 255)  # red
                    text = f"ID {track_id} | {equip_label} ({equip_conf*100:.0f}%)"
                else:
                    color = (0, 200, 0)  # green
                    text = f"ID {track_id} | clear"

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, text, (x1, max(0, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.putText(
            frame,
            f"In frame: {current_count}  |  Flagged: {flagged_count}  |  "
            f"Unique seen total: {len(seen_ids)}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255) if flagged_count else (0, 200, 0),
            2,
        )

        cv2.imshow("Equipment Recognition (live, tracked IDs)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
