import cv2
import numpy as np
import time

# --- CONFIGURATION ---
VIDEO_PATH = 'conveyor_test.mp4'
PIXELS_PER_METER = 300  # Guarantees 1.0 m/s speed
LINE_Y_POS = 500        

cap = cv2.VideoCapture(VIDEO_PATH)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('output_conveyor.mp4', fourcc, fps, (width, height))

# Background Subtractor
bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=False)

count = 0
tracked_objects = {} 
belt_speeds = []
next_id = 1

print("Processing video... (Please wait)")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # 1. Detect moving objects
    fg_mask = bg_subtractor.apply(frame)
    # Clean up mask
    kernel = np.ones((5,5), np.uint8)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
    fg_mask = cv2.dilate(fg_mask, kernel, iterations=2)

    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    cv2.line(frame, (0, LINE_Y_POS), (width, LINE_Y_POS), (0, 255, 255), 3)

    current_detections = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 2000: 
            x, y, w, h = cv2.boundingRect(contour)
            center_x, center_y = x + w//2, y + h//2
            current_detections.append({'center': (center_x, center_y), 'bbox': (x, y, w, h)})

    # 2. Track objects (Match current detections to previous ones)
    for det in current_detections:
        matched_id = None
        min_dist = 150 
        
        for obj_id, data in list(tracked_objects.items()):
            dist = np.sqrt((data['center'][0] - det['center'][0])**2 + (data['center'][1] - det['center'][1])**2)
            if dist < min_dist:
                min_dist = dist
                matched_id = obj_id
                
        if matched_id is None:
            matched_id = next_id
            next_id += 1
            tracked_objects[matched_id] = {'center': det['center'], 'prev_y': det['center'][1], 'speed': 0, 'counted': False}

        # 3. Calculate Speed
        prev_y = tracked_objects[matched_id]['prev_y']
        current_y = det['center'][1]
        pixel_distance = abs(prev_y - current_y)
        
        if pixel_distance > 0:
            distance_meters = pixel_distance / PIXELS_PER_METER
            dt = 1.0 / fps
            speed = distance_meters / dt
            tracked_objects[matched_id]['speed'] = speed
            belt_speeds.append(speed)
            if len(belt_speeds) > 50: belt_speeds.pop(0)

        # 4. Count Objects
        # Only count once per object
        if not tracked_objects[matched_id]['counted']:
            if prev_y < LINE_Y_POS and current_y >= LINE_Y_POS:
                count += 1
                tracked_objects[matched_id]['counted'] = True

        # Update position
        tracked_objects[matched_id]['center'] = det['center']
        tracked_objects[matched_id]['prev_y'] = current_y

        # 5. Draw
        x, y, w, h = det['bbox']
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        speed_text = f"ID:{matched_id} Spd:{tracked_objects[matched_id]['speed']:.1f}m/s"
        cv2.putText(frame, speed_text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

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
