import cv2
from ultralytics import YOLO
from tracker import Tracker
from behavior import BehaviorDetector
from motion import MotionDetector
import os

print("🔥 CODE STARTED")

# 👉 Change path if needed
video_path = "input_videos/sample.mp4"

if not os.path.exists(video_path):
    print("❌ Video file not found")
    exit()

# Load YOLO model
model = YOLO("yolov8n.pt")

tracker = Tracker()
behavior = BehaviorDetector()
motion = MotionDetector()

cap = cv2.VideoCapture(r"C:\Users\vadla\OneDrive\Desktop\suspicious_activity_detection_final\input_videos\sample.mp4")

if not cap.isOpened():
    print("❌ ERROR: Video not opening")
    exit()

print("✅ Video opened successfully")

while True:
    ret, frame = cap.read()
    if not ret:
        print("✅ Video Finished")
        break

    results = model(frame)
    detections = []

    # 🔹 Detect persons
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            if model.names[cls] == "person":
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                detections.append([x1, y1, x2, y2])

    # 🔹 Tracking
    tracked = tracker.update(detections)

    # 🔹 Motion detection
    motion_flag = motion.detect(frame)

    for x1, y1, x2, y2, obj_id in tracked:
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        alert = behavior.analyze(obj_id, cx, cy)

        label = f"ID {obj_id}"

        if alert:
            label += f" {alert}"

        if motion_flag:
            label += " ANOMALY"

        # Draw box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.putText(frame, label, (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

    cv2.imshow("Suspicious Activity Detection", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()