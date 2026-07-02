import cv2
import torch
import json
from torchvision import transforms, models
from PIL import Image

from ultralytics import YOLO  # YOLO person detection

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Load weapon classifier
with open("class_names.json", "r") as f:
    class_names = json.load(f)

model = models.resnet18()
model.fc = torch.nn.Linear(model.fc.in_features, len(class_names))
model.load_state_dict(torch.load("weapon_classifier.pth", map_location=DEVICE))
model.to(DEVICE)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# YOLO person detection model
yolo = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = yolo(frame)

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])

            # COCO class 0 = person
            if cls == 0:
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                person_crop = frame[y1:y2, x1:x2]

                if person_crop.size != 0:
                    img = Image.fromarray(cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB))
                    img = transform(img).unsqueeze(0).to(DEVICE)

                    with torch.no_grad():
                        out = model(img)
                        pred = torch.argmax(out, 1).item()
                        label = class_names[str(pred)]

                    cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
                    cv2.putText(frame, f"Person | {label}", (x1,y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    cv2.imshow("Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()