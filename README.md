# Guardex AI - Task 1: Real-time Conveyor Belt Counter

## Overview
This repository contains a real-time computer vision system designed to monitor a conveyor belt using a camera feed. It calculates three live metrics:
1. Total object count.
2. Individual object speed.
3. Average conveyor belt speed.

## Architecture & Approach
The system is optimized for edge devices, prioritizing inference speed while maintaining accuracy.

*   **Model Selection:** Instead of a heavy deep-learning model (like YOLO) which struggles with unlabelled factory parts, I used **OpenCV Background Subtraction (MOG2)**. This is a highly robust, lightweight industrial technique that isolates moving objects from the static belt.
*   **Tracking:** I implemented a custom **Centroid Tracker**. It matches the center point of detected objects across frames to assign unique IDs and prevent double-counting.
*   **Counting Logic:** A virtual **Line of Interest (LOI)** is drawn horizontally. Objects are counted only once when their center crosses this line, tracked via a `counted` boolean flag.
*   **Speed Calculation:** Speed is calculated by measuring the pixel displacement of an object's center between frames, converting pixels to meters (via `PIXELS_PER_METER`), and dividing by the time delta. The average belt speed is smoothed using a rolling window.

## Synthetic Video Generation
Because real factory CCTV footage was unavailable for testing, I included `make_video.py`. This script generates a synthetic conveyor belt video with red boxes moving at a mathematically known speed (10 pixels/frame). This allowed for exact calibration of the speed algorithm.

## Handling Real-World Conditions
*   **Changing Light:** The MOG2 algorithm is inherently robust to lighting changes as it continuously learns the background.
*   **Edge Device Constraints:** The pipeline is lightweight and achieves 30+ FPS on standard CPU without needing a GPU.
*   **Noise Reduction:** Morphological operations (erosion/dilation) are applied to the mask to remove small noise and fill gaps.

## How to Run
1. Clone this repository.
2. Install dependencies: 
   ```bash
   pip install opencv-python numpy
