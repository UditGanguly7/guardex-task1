# Guardex AI - Task 1: Real-time Conveyor Belt Counter

## Overview
This repository contains a real-time computer vision system designed to monitor a conveyor belt using a CCTV-style camera feed. It calculates three live metrics:
1. Total object count.
2. Individual object speed.
3. Average conveyor belt speed.

## Architecture & Approach
The system is built for deployment on edge devices, prioritizing inference speed while maintaining accuracy.

*   **Model Selection:** I used **YOLOv8n (Nano)**. Larger models (like YOLOv8x) provide higher accuracy but severely bottleneck FPS on edge hardware. The Nano model is optimized for real-time processing.
*   **Tracking:** I integrated **ByteTrack** (via Ultralytics). This is crucial for preventing double-counting. Without tracking, an object might be counted multiple times across consecutive frames.
*   **Counting Logic:** Instead of counting every frame, I defined a virtual **Line of Interest (LOI)**. An object is only counted when its center point crosses this line, mimicking how physical sensors work.
*   **Speed Calculation:** 
    *   **Object Speed:** Calculated by measuring the pixel displacement of an object's center point between frames, converting pixels to meters (via a `PIXELS_PER_METER` calibration constant), and multiplying by the video FPS.
    *   **Belt Speed:** Estimated by taking a moving average of the speeds of all detected objects. This smooths out anomalies (e.g., an object stopping briefly).

## Handling Real-World Factory Conditions
The scenario explicitly mentioned challenging environments. I addressed these:
*   **Changing Light:** I implemented **CLAHE** (Contrast Limited Adaptive Histogram Equalization) as a preprocessing step. This normalizes lighting conditions before the frame reaches the neural network, preventing the model from failing in low-light or high-glare factory settings.
*   **Edge Device Constraints:** The video is resized to 1280x720 before inference. This drastically reduces computational load while remaining sufficient for accurate detection.
*   **Console Spam Prevention:** The tracking loop is set to `verbose=False` to prevent the terminal from being flooded with per-frame logs, allowing for clean monitoring of the final output.

## How to Run
1. Clone this repository.
2. Install dependencies: 
   ```bash
   pip install ultralytics opencv-python numpy
