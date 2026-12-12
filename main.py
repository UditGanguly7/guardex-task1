import cv2
import numpy as np
from ultralytics import YOLO
import time

# --- CONFIGURATION ---
MODEL = 'yolov8n.pt' 
VIDEO_PATH = 'conveyor_test.mp4'
PIXELS_PER_METER = 300  # Adjusted for the new video
LINE_Y_POS = 500        # The horizontal line for counting

print("Loading YOLO model...")
model = YOLO(MODEL)

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"Error: Could not open video file {VIDEO_PATH}")
    exit()

# Get video properties
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

# Video Writer setup
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('output_conveyor.mp4', fourcc, fps, (1280, 720))

# Tracking state
count = 0
tracked_objects = {} 
belt_speeds = [] # To calculate average belt speed

print("Processing video... (Please wait, this will take a minute)")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # --- PRE-PROCESSING ---
    # Resize for faster edge processing (maintains aspect ratio roughly)
    frame = cv2.resize(frame, (1280, 720))
    width, height = 1280, 720
    
    # Enhance contrast for CCTV-like footage
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    cl = clahe.apply(l)
    enhanced_frame = cv2.cvtColor(cv2.merge((cl,a,b)), cv2.COLOR_LAB2BGR)

    # --- INFERENCE & TRACKING ---
    # verbose=False stops the console spam
    results = model.track(enhanced_frame, persist=True, conf=0.3, tracker="bytetrack.yaml", verbose=False)
    
    # Draw the counting line
    cv2.line(frame, (0, LINE_Y_POS), (width, LINE_Y_POS), (0, 0, 255), 3)

    if results[0].boxes and results[0].boxes.id is not None:
        boxes = results[0].boxes.xywh.cpu().numpy()
        track_ids = results[0].boxes.id.int().cpu().tolist()
        classes = results[0].boxes.cls.int().cpu().tolist()

        for box, track_id, cls in zip(boxes, track_ids, classes):
            # We only want to track people (class 0) for this demo
            if cls != 0:
                continue

            x, y, w, h = box
            center_x, center_y = int(x), int(y)

            current_speed = 0
            
            # Speed Calculation
            if track_id in tracked_objects:
                prev_y = tracked_objects[track_id]['prev_y']
                pixel_distance = abs(prev_y - center_y)
                
                if pixel_distance > 2: 
                    distance_meters = pixel_distance / PIXELS_PER_METER
                    dt = 1.0 / fps
                    current_speed = distance_meters / dt
                    belt_speeds.append(current_speed)
                    
                    # Keep list manageable
                    if len(belt_speeds) > 30:
                        belt_speeds.pop(0)

                # Counting Logic (Crossing the line)
                if prev_y < LINE_Y_POS and center_y >= LINE_Y_POS:
                    count += 1
            
            tracked_objects[track_id] = {'prev_y': center_y}

            # Drawing Bounding Box
            cv2.rectangle(frame, (int(x-w/2), int(y-h/2)), (int(x+w/2), int(y+h/2)), (0, 255, 0), 2)
            
            # Drawing Speed text
            cv2.putText(frame, f"ID:{track_id} Spd:{current_speed:.1f}m/s", 
                        (int(x-w/2), int(y-h/2)-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # --- HUD ---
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
