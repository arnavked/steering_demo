import cv2
import math
import time
import os
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

# 1. Load YOLO (Object Detection)
det_model = YOLO("detection.onnx", task="detect")

# 2. Load Segmentation 
model_path = os.path.abspath("drivable_seg_true.onnx")
seg_session = ort.InferenceSession(model_path, providers=["DmlExecutionProvider", "CPUExecutionProvider"])
print("Both models loaded ✓")

class PID:
    def __init__(self):
        self.kp, self.ki, self.kd = 28, 0.4, 6
        self.integral, self.prev = 0, 0
    def compute(self, error, dt=0.033):
        self.integral += error * dt
        deriv = (error - self.prev) / dt
        self.prev = error
        return max(-35, min(35, self.kp * error + self.ki * self.integral + self.kd * deriv))

pid = PID()
prev_time = time.time()

video_path = "driving_video(4).mp4"
if not os.path.exists(video_path):
    print(f"ERROR: Could not find {video_path}")
    exit()

cap = cv2.VideoCapture(video_path)
print("Running Video — press Q to quit")

VEHICLE_CLASSES = ['car','truck','bus','motorcycle','bicycle','person']

def run_drivable_seg(frame):
    H, W = frame.shape[:2]
    img = cv2.resize(frame, (640, 384))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = (img - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    img = img.transpose(2, 0, 1)[np.newaxis, :].astype(np.float32)

    output = seg_session.run(["drivable_mask"], {"image": img})[0]
    mask_small = output[0, 0]
    mask_small = (mask_small < 0.5).astype(np.uint8)
    mask = cv2.resize(mask_small, (W, H), interpolation=cv2.INTER_NEAREST)

    drivable_pct = mask.sum() / (W * H) * 100
    
    # FIX: The hood of the car is blocking the bottom 15% of the video!
    # We now slice the mask to only look at the road *above* the hood, 
    # but below the horizon.
    bottom_mask = mask[int(H * 0.60):int(H * 0.85), :]
    road_pixels_x = np.where(bottom_mask > 0)[1]
    road_center = int(np.mean(road_pixels_x)) if len(road_pixels_x) > 50 else None

    return mask, drivable_pct, road_center

frame_count = 0
cached_mask, cached_road_center = None, None
cached_drivable_pct = 0

while True:
    ret, frame = cap.read()
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        continue

    frame = cv2.resize(frame, (1024, 576))
    H, W = frame.shape[:2]
    now = time.time()
    dt = max(now - prev_time, 0.001)
    prev_time = now

    # ── SMART SCHEDULING ──
    if frame_count % 3 == 0 or cached_mask is None:
        cached_mask, cached_drivable_pct, cached_road_center = run_drivable_seg(frame)
    frame_count += 1

    mask_smoothed = cv2.GaussianBlur(cached_mask * 255, (21, 21), 0)
    overlay_color = np.zeros_like(frame)
    overlay_color[:, :, 1] = 200 
    overlay_color[:, :, 0] = 100 
    
    # Bumped opacity back up to 0.55 so you can see the mask clearly again
    alpha = (mask_smoothed / 255.0) * 0.55 
    alpha_3d = np.repeat(alpha[:, :, np.newaxis], 3, axis=2)
    annotated = (frame * (1 - alpha_3d) + overlay_color * alpha_3d).astype(np.uint8)

    if cached_road_center is not None:
        cv2.circle(annotated, (cached_road_center, int(H * 0.75)), 8, (255, 0, 255), -1, cv2.LINE_AA)

    # ── YOLO ──
    det_results = det_model(frame, conf=0.45, imgsz=640, verbose=False)[0]
    centers = []
    
    for box in det_results.boxes:
        cls_name = det_model.names[int(box.cls[0])]
        if cls_name not in VEHICLE_CLASSES:
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        centers.append(float((x1 + x2) / 2))
        conf = float(box.conf[0])
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 200, 255), 2, cv2.LINE_AA)
        cv2.putText(annotated, f"{cls_name} {conf:.2f}", (x1, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA)

    # ── Steering Logic ──
    if cached_road_center is not None and cached_drivable_pct > 5:
        offset = cached_road_center - W / 2
        source = "ROAD SEG"
    elif centers:
        avg_center = sum(centers) / len(centers)
        offset = avg_center - W / 2
        source = "OBSTACLE"
    else:
        offset = 0
        source = "NONE"

    error = offset / (W / 2)
    angle = pid.compute(error, dt) if source != "NONE" else 0.0

    direction = "STRAIGHT" if abs(angle) < 3 else "TURN RIGHT" if angle > 0 else "TURN LEFT"
    dir_color = (0, 255, 100) if abs(angle) < 3 else ((0, 165, 255) if angle > 0 else (255, 80, 80))

    cv2.line(annotated, (W//2, 0), (W//2, H), (0, 255, 100), 1, cv2.LINE_AA)

    # ── DYNAMIC STEERING WHEEL HUD ──
    wx, wy, wr = 90, H - 110, 55 
    
    cv2.circle(annotated, (wx, wy), wr, (40, 40, 40), 8, cv2.LINE_AA)
    cv2.circle(annotated, (wx, wy), wr, (150, 150, 150), 2, cv2.LINE_AA)
    
    theta = math.radians(angle * 2.5)

    l_x = int(wx + (wr - 4) * math.cos(theta + math.pi))       
    l_y = int(wy + (wr - 4) * math.sin(theta + math.pi))
    r_x = int(wx + (wr - 4) * math.cos(theta))                 
    r_y = int(wy + (wr - 4) * math.sin(theta))
    b_x = int(wx + (wr - 4) * math.cos(theta + math.pi/2))     
    b_y = int(wy + (wr - 4) * math.sin(theta + math.pi/2))
    t_x = int(wx + wr * math.cos(theta - math.pi/2))           
    t_y = int(wy + wr * math.sin(theta - math.pi/2)) 

    cv2.line(annotated, (wx, wy), (l_x, l_y), (100, 100, 100), 6, cv2.LINE_AA)
    cv2.line(annotated, (wx, wy), (r_x, r_y), (100, 100, 100), 6, cv2.LINE_AA)
    cv2.line(annotated, (wx, wy), (b_x, b_y), (100, 100, 100), 6, cv2.LINE_AA)

    cv2.circle(annotated, (wx, wy), 14, (60, 60, 60), -1, cv2.LINE_AA)
    cv2.circle(annotated, (wx, wy), 5, (150, 150, 150), -1, cv2.LINE_AA)
    cv2.circle(annotated, (t_x, t_y), 5, dir_color, -1, cv2.LINE_AA) 

    cv2.putText(annotated, direction, (wx - 45, wy + wr + 25), cv2.FONT_HERSHEY_DUPLEX, 0.5, dir_color, 1, cv2.LINE_AA)

    # Info Panel
    cv2.rectangle(annotated, (0, 0), (330, 190), (0, 0, 0), -1)
    cv2.rectangle(annotated, (0, 0), (330, 190), (70, 70, 70), 1)
    cv2.putText(annotated, f"Detections  : {len(centers)}", (10, 28),  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1, cv2.LINE_AA)
    cv2.putText(annotated, f"Drivable    : {cached_drivable_pct:.1f}%", (10, 54),  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100,255,100), 1, cv2.LINE_AA)
    cv2.putText(annotated, f"Road center : {cached_road_center if cached_road_center else 'N/A'}", (10, 80),  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,255), 1, cv2.LINE_AA)
    cv2.putText(annotated, f"Offset      : {int(offset):+d} px", (10, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1, cv2.LINE_AA)
    cv2.putText(annotated, f"Angle       : {angle:+.1f} deg", (10, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1, cv2.LINE_AA)
    cv2.putText(annotated, f"Source      : {source}", (10, 158), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1, cv2.LINE_AA)
    cv2.putText(annotated, f"Action      : {direction}", (10, 184), cv2.FONT_HERSHEY_DUPLEX, 0.6, dir_color, 1, cv2.LINE_AA)

    fps = int(1.0 / dt)
    cv2.putText(annotated, f"FPS: {fps}", (W - 100, 30), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 255), 1, cv2.LINE_AA)

    cv2.imshow("Direct Video Inference Test", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Stopped")