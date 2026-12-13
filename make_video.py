import cv2
import numpy as np

width, height = 1280, 720
fps = 30
duration_sec = 10
total_frames = fps * duration_sec

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('conveyor_test.mp4', fourcc, fps, (width, height))

print("Generating perfect conveyor belt video...")

boxes = [
    {'x': 300, 'y': -100, 'w': 100, 'h': 100},
    {'x': 600, 'y': -400, 'w': 100, 'h': 100},
    {'x': 900, 'y': -700, 'w': 100, 'h': 100}
]

speed_pixels_per_frame = 10 

for frame_num in range(total_frames):
    frame = np.ones((height, width, 3), dtype=np.uint8) * 80 
    
    # Moving texture lines (helps background subtractor)
    offset = (frame_num * speed_pixels_per_frame) % 50
    for i in range(-50, height, 50):
        cv2.line(frame, (0, i + offset), (width, i + offset), (60, 60, 60), 2)

    for box in boxes:
        box['y'] += speed_pixels_per_frame
        x, y, w, h = box['x'], int(box['y']), box['w'], box['h']
        if y < height and y > -h:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), -1)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 0), 2)
        
    out.write(frame)

out.release()
print("Done! 'conveyor_test.mp4' created.")

