import cv2
from ultralytics import YOLO

# Use the standard nano model (it downloads automatically)
model = YOLO("yolov8n.pt")

def process_mobile_detection(frame):
    results = model(frame, verbose=False)
    mobile_detected = False

    for result in results:
        for box in result.boxes:
            conf = float(box.conf[0])
            cls = int(box.cls[0])

            # Class 67 is 'cell phone' in COCO dataset
            if cls == 67 and conf > 0.5:  
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                label = f"Mobile ({conf:.2f})"

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                mobile_detected = True
    
    return frame, mobile_detected