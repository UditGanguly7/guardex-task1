import cv2
import numpy as np
from ultralytics import YOLO
import time
from collections import deque

# --- CONFIGURATION ---
MODEL = 'yolov8n.pt' 
VIDEO_PATH = 'conveyor_test.mp4'
PIXELS_PER_METER = 300  
LINE_Y_POS = 500        

print("Loading YOLO model...")
model = YOLO(MODEL)

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"Error: Could not open video file {VIDEO_PATH}")
    exit()

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('output_conveyor.mp4', fourcc, fps, (1280, 720))

# Tracking state
count = 0
tracked_objects = {} # {id: {'history': deque, 'last_speed': float}}
belt_speeds = [] 

print("Processing video... (Please wait, this will take a minute)")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Resize and enhance
    frame = cv2.resize(frame, (1280, 720))
    width, height = 1280, 720
    
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    cl = clahe.apply(l)
    enhanced_frame = cv2.cvtColor(cv2.merge((cl,a,b)), cv2.COLOR_LAB2BGR)

    # Inference
    results = model.track(enhanced_frame, persist=True, conf=0.3, tracker="bytetrack.yaml", verbose=False)
    
    cv2.line(frame, (0, LINE_Y_POS), (width, LINE_Y_POS), (0, 0, 255), 3)

    if results[0].boxes and results[0].boxes.id is not None:
        boxes = results[0].boxes.xywh.cpu().numpy()
        track_ids = results[0].boxes.id.int().cpu().tolist()
        classes = results[0].boxes.cls.int().cpu().tolist()

        for box, track_id, cls in zip(boxes, track_ids, classes):
            # 2=Cars, 3=Motorcycles, 5=Bus, 7=Truck.
            if cls not in [2, 3, 5, 7]:
                continue

            x, y, w, h = box
            center_x, center_y = int(x), int(y)

            # Initialize new track
            if track_id not in tracked_objects:
                tracked_objects[track_id] = {
                    'history': deque(maxlen=5), 
                    'last_speed': 0.0
                }

            # Add current position to history
            tracked_objects[track_id]['history'].append((center_y, time.time()))
            
            # Speed calculation with smoothing
            current_speed = 0
            history = tracked_objects[track_id]['history']
            
            if len(history) >= 2:
                first_y, first_time = history[0]
                last_y, last_time = history[-1]
                
                dt = last_time - first_time
                if dt > 0:
                    pixel_distance = abs(last_y - first_y)
                    distance_meters = pixel_distance / PIXELS_PER_METER
                    current_speed = distance_meters / dt
                    
                    tracked_objects[track_id]['last_speed'] = current_speed
                    belt_speeds.append(current_speed)
                    if len(belt_speeds) > 50:
                        belt_speeds.pop(0)

            display_speed = tracked_objects[track_id]['last_speed']

            # Counting Logic
            prev_y = history[0][0] if len(history) > 1 else center_y
            if prev_y < LINE_Y_POS and center_y >= LINE_Y_POS:
                count += 1

            # Drawing
            cv2.rectangle(frame, (int(x-w/2), int(y-h/2)), (int(x+w/2), int(y+h/2)), (0, 255, 0), 2)
            cv2.putText(frame, f"ID:{track_id} Spd:{display_speed:.1f}m/s", 
                        (int(x-w/2), int(y-h/2)-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # HUD
    avg_belt_speed = np.mean(belt_speeds) if belt_speeds else 0.0
    cv2.putText(frame, f"Total Count: {count}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"Avg Belt Speed: {avg_belt_speed:.2f} m/s", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    cv2.putText(frame, f"FPS: {fps}", (width - 150, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    out.write(frame)

cap.release()
out.release()
cv2.destroyAllWindows()
print(f"Done! Total objects counted: {count}")
print("Video saved as: output_conveyor.mp4")
