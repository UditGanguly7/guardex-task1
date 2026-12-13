import cv2
import numpy as np

# --- CONFIGURATION ---
IMAGE_PATH = 'input_image.jpg'
OUTPUT_PATH = 'output_image.jpg'

image = cv2.imread(IMAGE_PATH)
if image is None:
    print(f"Error: Could not load {IMAGE_PATH}.")
    exit()

image = cv2.resize(image, (800, 800))
output_image = image.copy()
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# --- HSV RANGES ---
# Red (Apples)
lower_red1 = np.array([0, 120, 70])
upper_red1 = np.array([10, 255, 255])
lower_red2 = np.array([170, 120, 70])
upper_red2 = np.array([180, 255, 255])

# Orange (Oranges)
lower_orange = np.array([10, 120, 70])
upper_orange = np.array([25, 255, 255])

mask_red = cv2.inRange(hsv, lower_red1, upper_red1) + cv2.inRange(hsv, lower_red2, upper_red2)
mask_orange = cv2.inRange(hsv, lower_orange, upper_orange)

# Aggressive Cleanup (Merge highlights/shadows)
kernel = np.ones((15, 15), np.uint8)
mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_CLOSE, kernel)
mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, kernel)

mask_orange = cv2.morphologyEx(mask_orange, cv2.MORPH_CLOSE, kernel)
mask_orange = cv2.morphologyEx(mask_orange, cv2.MORPH_OPEN, kernel)

def detect_fruits(mask, color, label, output_img):
    count = 0
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        
        # 1. Filter by size (ignores tiny grapes/berries, ignores huge watermelons)
        if 3000 < area < 25000: 
            
            # 2. Filter by circularity (fruits are round)
            (x, y), radius = cv2.minEnclosingCircle(cnt)
            circle_area = np.pi * (radius ** 2)
            circularity = area / circle_area
            
            # Only keep objects that are at least 65% of a perfect circle
            if circularity > 0.65:
                # Get bounding box
                x, y, w, h = cv2.boundingRect(cnt)
                aspect_ratio = float(w)/h
                
                # Ensure it's not a long weird shape
                if 0.7 <= aspect_ratio <= 1.3:
                    cv2.rectangle(output_img, (x, y), (x+w, y+h), color, 3)
                    cv2.putText(output_img, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                    count += 1
    return count

# Run detection
apple_count = detect_fruits(mask_red, (0, 0, 255), "Apple", output_image)
orange_count = detect_fruits(mask_orange, (0, 165, 255), "Orange", output_image)

# HUD
cv2.putText(output_image, f"Apples Detected: {apple_count}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
cv2.putText(output_image, f"Oranges Detected: {orange_count}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 3)

cv2.imwrite(OUTPUT_PATH, output_image)
print(f"Done! Detected {apple_count} apples and {orange_count} oranges.")
