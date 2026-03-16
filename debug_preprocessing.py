import cv2
import numpy as np
import os
import matplotlib.pyplot as plt

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VAL_DIR = os.path.join(BASE_DIR, 'data', 'processed', 'yolo_dataset', 'images', 'val')
OUTPUT_DIR = "debug_cleaning"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def clean_breast_mask(img_path):
    # 1. Read Image
    img = cv2.imread(img_path)
    if img is None: return None, None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 2. Thresholding + Morph
    _, thresh = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)
    kernel = np.ones((15, 15), np.uint8) 
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    
    # 3. Find Contours
    # CHAIN_APPROX_NONE keeps all points, avoid unnecessary simplification at this stage if we handle later
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    
    if not contours:
        return img, img 
        
    # 4. Find Largest Contour
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    largest_contour = contours[0]
    
    # 5. Smooth Contour (Reduce jagged steps)
    epsilon = 0.002 * cv2.arcLength(largest_contour, True)
    approx_contour = cv2.approxPolyDP(largest_contour, epsilon, True)
    
    # 6. Create Soft Mask
    mask = np.zeros_like(gray)
    cv2.drawContours(mask, [approx_contour], -1, 255, -1)
    
    # Smooth the mask edges to avoid hard pixel steps
    mask = cv2.GaussianBlur(mask, (31, 31), 10)
    
    # Normalize mask to 0..1 float
    mask_float = mask.astype(np.float32) / 255.0
    
    # 7. Apply Mask (Soft Blend)
    # Background => 0. Foreground => Original. Edges => Blended.
    cleaned_float = img.astype(np.float32) * mask_float[..., np.newaxis] # Expand mask to 3 channels
    cleaned = cleaned_float.astype(np.uint8)
    
    # 8. Crop to Bounding Box of the smoothed contour
    x, y, w, h = cv2.boundingRect(approx_contour)
    # Add padding
    pad = 20
    h_img, w_img = img.shape[:2]
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(w_img, x + w + pad)
    y2 = min(h_img, y + h + pad)
    
    cropped = cleaned[y1:y2, x1:x2]
    
    return img, cropped

def run_test():
    if not os.path.exists(VAL_DIR):
        print(f"Validation dir not found: {VAL_DIR}")
        return

    files = [f for f in os.listdir(VAL_DIR) if f.endswith('.jpg')]
    # Pick 5 random
    import random
    selected = random.sample(files, min(len(files), 10))
    
    for i, f in enumerate(selected):
        path = os.path.join(VAL_DIR, f)
        original, cleaned = clean_breast_mask(path)
        
        if original is None: continue
        
        # Stack side by side (resize cleaned to match height of original for viz)
        h, w = original.shape[:2]
        h_c, w_c = cleaned.shape[:2]
        
        scale = h / h_c
        cleaned_resized = cv2.resize(cleaned, (int(w_c * scale), h))
        
        combined = np.hstack([original, cleaned_resized])
        
        save_path = os.path.join(OUTPUT_DIR, f"clean_{f}")
        cv2.imwrite(save_path, combined)
        print(f"Saved {save_path}")

if __name__ == "__main__":
    run_test()
