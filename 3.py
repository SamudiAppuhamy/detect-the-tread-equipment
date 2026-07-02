"""
person_detect.py
-----------------
Live webcam person detection WITH persistent unique IDs. No training needed
— uses YOLO26's built-in tracker (pretrained on COCO, "person" is class 0).

Each person keeps the SAME ID number as long as they stay visible/tracked,
even as they move around the frame (this is different from just numbering
boxes fresh every frame — that would reassign random numbers each frame).

Install:
  pip install -U ultralytics opencv-python

Run:
  python person_detect.py

Press 'q' to quit the window.
"""

import cv2
from ultralytics import YOLO

CAMERA_INDEX = 0
PERSON_CLASS_ID = 0  # "person" class id in COCO

yolo = YOLO("yolo26n.pt")  # auto-downloads on first run


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Could not open camera. Try a different CAMERA_INDEX.")
        return

    print("Press 'q' to quit.")
    seen_ids = set()  # tracks every unique ID ever seen this session

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # persist=True keeps the tracker's internal state between frames,
        # so the same person keeps the same ID as long as they're tracked.
        results = yolo.track(
            frame, persist=True, classes=[PERSON_CLASS_ID], verbose=False
        )[0]

        current_count = 0
        if results.boxes is not None and results.boxes.id is not None:
            boxes = results.boxes.xyxy.cpu().numpy()
            ids = results.boxes.id.cpu().numpy().astype(int)
            confs = results.boxes.conf.cpu().numpy()

            for (x1, y1, x2, y2), track_id, conf in zip(boxes, ids, confs):
                x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
                current_count += 1
                seen_ids.add(track_id)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
                cv2.putText(
                    frame,
                    f"ID {track_id} ({conf*100:.0f}%)",
                    (x1, max(0, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 200, 0),
                    2,
                )

        cv2.putText(
            frame,
            f"In frame now: {current_count}  |  Unique people seen total: {len(seen_ids)}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
        )

        cv2.imshow("Person Detection (live, unique IDs)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
