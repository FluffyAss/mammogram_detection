import cv2
import numpy as np
import os
import torch
from src.utils.cleaning import clean_breast_mask
from src.pipeline.predict_hybrid import HybridPredictor

def verify_cleaning():
    # 1. Ask user for the image path (or hardcode a test one from the screenshot if we knew it)
    # We'll just pick a random one from yolo_dataset/images/val to illustrate
    val_dir = r"C:\Users\APIN\PycharmProjects\mag_mammogram_detection\data\processed\yolo_dataset\images\val"
    
    if not os.path.exists(val_dir):
        print(f"Directory not found: {val_dir}")
        return

    # User screenshot looks like a full image on left, Grad-CAM on right.
    # Let's try to process a few images and see if cleaning works.
    files = [f for f in os.listdir(val_dir) if f.upper().endswith('.JPG')]
    
    # Create output dir
    out_dir = "debug_cleaning_verification"
    os.makedirs(out_dir, exist_ok=True)
    
    print(f"Testing cleaning on 5 random images from {val_dir}...")
    
    predictor = HybridPredictor() # Just to print which model it loads
    
    # Try to find the specific tough case first
    specific_file = "ddsm_1299.jpg"
    if specific_file in files:
        print(f"Found specific test file: {specific_file}")
        files = [specific_file] + [f for f in files if f != specific_file]
    else:
        print(f"Specific file {specific_file} not found, using randoms.")
        import random
        random.shuffle(files)
    
    for f in files[:5]:
        path = os.path.join(val_dir, f)
        original = cv2.imread(path)
        if original is None: continue
        
        # Test basic cleaning function
        cleaned = clean_breast_mask(original)
        
        # Compare
        h, w = original.shape[:2]
        
        if cleaned is None:
            print(f"Cleaning FAILED (returned None) for {f}")
            res_viz = original
        else:
            # Resize cleaned to match original height for side-by-side
            h_c, w_c = cleaned.shape[:2]
            scale = h / h_c
            cleaned_resized = cv2.resize(cleaned, (int(w_c * scale), h))
            
            # Combine
            res_viz = np.hstack([original, cleaned_resized])
            print(f"Cleaning SUCCESS for {f}")
            
        cv2.imwrite(os.path.join(out_dir, f"check_{f}"), res_viz)
        
    print(f"\nCheck the folder '{out_dir}' to see if artifacts (labels) are removed.")
    print("If the image on the right still has labels, then preprocessing is failing.")

if __name__ == "__main__":
    verify_cleaning()
