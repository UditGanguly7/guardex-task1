# Guardex AI - Task 1: Real-time Conveyor Belt Counter

## Approach
- **Model:** YOLOv8n (Nano) for real-time edge inference.
- **Tracking:** ByteTrack for object tracking to prevent double-counting.
- **Preprocessing:** CLAHE applied to enhance low-light CCTV footage.
- **Logic:** Calculates count via a virtual Line of Interest (LOI), calculates object speed via pixel displacement, and averages speeds to estimate belt speed.

## How to run
1. Install requirements: `pip install ultralytics opencv-python numpy`
2. Place your test video as `conveyor_test.mp4` in the root directory.
3. Run: `python3 main.py`
4. Output will be saved as `output_conveyor.mp4`.
