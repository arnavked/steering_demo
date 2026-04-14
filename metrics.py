import cv2
import math
import time
import numpy as np
from ultralytics import YOLO

model = YOLO("yolo11s.pt", task="detect")

VEHICLE_CLASSES = ['car', 'truck', 'bus', 'motorcycle', 'bicycle', 'person']

# Metrics storage
fps_list = []
latency_list = []
angle_list = []
confidence_list = []
detection_counts = []

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Measuring metrics for 100 frames... point camera at road or show car images")
print("Press Q to stop early\n")

frame_count = 0
TARGET_FRAMES = 100

prev_angle = 0.0

class PID:
    def __init__(self):
        self.kp, self.ki, self.kd = 28, 0.4, 6
        self.integral = 0
        self.prev = 0
    def compute(self, error, dt=0.033):
        self.integral += error * dt
        deriv = (error - self.prev) / dt
        self.prev = error
        out = self.kp * error + self.ki * self.integral + self.kd * deriv
        return max(-35, min(35, out))

pid = PID()

while frame_count < TARGET_FRAMES:
    ret, frame = cap.read()
    if not ret:
        break

    W = frame.shape[1]

    # Measure latency (inference only)
    t_start = time.time()
    results = model(frame, conf=0.45, imgsz=640, verbose=False)[0]
    t_end = time.time()

    latency_ms = (t_end - t_start) * 1000
    fps = 1000 / latency_ms

    # Get detections
    centers = []
    confs = []
    for box in results.boxes:
        cls_name = model.names[int(box.cls[0])]
        if cls_name not in VEHICLE_CLASSES:
            continue
        x1, y1, x2, y2 = box.xyxy[0]
        centers.append(float((x1 + x2) / 2))
        confs.append(float(box.conf[0]))

    # Steering angle
    if centers:
        avg_center = sum(centers) / len(centers)
        error = (avg_center - W / 2) / (W / 2)
        angle = pid.compute(error)
    else:
        angle = 0.0

    # Steering deviation frame to frame
    deviation = abs(angle - prev_angle)
    prev_angle = angle

    # Store metrics
    fps_list.append(fps)
    latency_list.append(latency_ms)
    angle_list.append(deviation)
    detection_counts.append(len(centers))
    if confs:
        confidence_list.append(sum(confs) / len(confs))

    frame_count += 1
    print(f"Frame {frame_count:3d}/100 | FPS: {fps:5.1f} | "
          f"Latency: {latency_ms:6.1f}ms | "
          f"Detections: {len(centers)} | "
          f"Angle: {angle:+6.1f}°", end="\r")

    cv2.imshow("Measuring...", results.plot())
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# ── Print final metrics ───────────────────────────────────────────────
print("\n\n" + "="*50)
print("         FINAL METRICS REPORT")
print("="*50)

avg_fps        = sum(fps_list) / len(fps_list)
min_fps        = min(fps_list)
max_fps        = max(fps_list)

avg_latency    = sum(latency_list) / len(latency_list)
min_latency    = min(latency_list)
max_latency    = max(latency_list)

avg_deviation  = sum(angle_list) / len(angle_list)
max_deviation  = max(angle_list)

avg_conf       = sum(confidence_list) / len(confidence_list) if confidence_list else 0
avg_detections = sum(detection_counts) / len(detection_counts)
frames_with_det = sum(1 for d in detection_counts if d > 0)

print(f"\n FPS")
print(f"   Average : {avg_fps:.1f} FPS")
print(f"   Min     : {min_fps:.1f} FPS")
print(f"   Max     : {max_fps:.1f} FPS")

print(f"\n Inference Latency")
print(f"   Average : {avg_latency:.1f} ms")
print(f"   Min     : {min_latency:.1f} ms")
print(f"   Max     : {max_latency:.1f} ms")

print(f"\n Detection")
print(f"   Avg confidence     : {avg_conf*100:.1f}%")
print(f"   Avg detections/frame: {avg_detections:.1f}")
print(f"   Frames with detection: {frames_with_det}/{frame_count} "
      f"({frames_with_det/frame_count*100:.1f}%)")

print(f"\n Steering")
print(f"   Avg frame-to-frame deviation : {avg_deviation:.2f} deg")
print(f"   Max frame-to-frame deviation : {max_deviation:.2f} deg")
print(f"   Stability (lower is better)  : "
      f"{'STABLE' if avg_deviation < 5 else 'NEEDS TUNING'}")

print("\n" + "="*50)
print(" RESUME-READY METRICS")
print("="*50)
print(f" Achieved {avg_fps:.0f} FPS real-time inference "
      f"({avg_latency:.0f}ms latency) on CPU")
print(f" Average detection confidence: {avg_conf*100:.0f}%")
print(f" Steering deviation: {avg_deviation:.1f} deg avg, "
      f"{max_deviation:.1f} deg max")
print(f" Detection rate: {frames_with_det/frame_count*100:.0f}% of frames")
print("="*50)