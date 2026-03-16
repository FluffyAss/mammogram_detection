
import pandas as pd
import os
import sys

# ...
from src.utils.config import DDSM_META_FILE, DDSM_RAW_DIR

def debug_mask(row_idx=706):
    print(f"DEBUGGING Row {row_idx}...")
    
    # 1. Load CSV
    df = pd.read_csv(DDSM_META_FILE)
    if row_idx >= len(df):
        print(f"Index {row_idx} out of bounds (Max: {len(df)-1})")
        return
        
    row = df.iloc[row_idx]
    
    img_path_raw = row['image file path']
    mask_path_raw = row['ROI mask file path']
    crop_path_raw = row['cropped image file path']
    
    print(f"CSV Image Path: {img_path_raw}")
    print(f"CSV Mask Path: {mask_path_raw}")
    print(f"CSV Crop Path: {crop_path_raw}")
    
    # 2. Resolve UID directories
    img_files = img_path_raw.strip().split('/')
    if len(img_files) >= 3: img_uid = img_files[2]
    else: img_uid = "INVALID"
    
    mask_files = mask_path_raw.strip().split('/')
    if len(mask_files) >= 3: mask_uid = mask_files[2]
    else: mask_uid = "INVALID"
    
    jpeg_root = os.path.join(DDSM_RAW_DIR, 'jpeg')
    img_dir = os.path.join(jpeg_root, img_uid)
    mask_dir = os.path.join(jpeg_root, mask_uid)
    
    print(f"Resolved Image Dir: {img_dir}")
    print(f"Resolved Mask Dir: {mask_dir}")
    
    # 3. Check Directory Contents
    if os.path.exists(img_dir):
        print("Image Dir Contents:", os.listdir(img_dir))
    else:
        print("Image Dir Missing!")
        
    if os.path.exists(mask_dir):
        print("Mask Dir Contents:", os.listdir(mask_dir))
    else:
        print("Mask Dir Missing!")
        
    # 4. Check logic
    def find_first(directory):
        if not os.path.exists(directory): return None
        for fname in os.listdir(directory):
            if fname.lower().endswith('.jpg'):
                return os.path.join(directory, fname)
        return None
        
    selected_mask = find_first(mask_dir)
    print(f"Selected Mask: {selected_mask}")
    
    # 5. Check if there are multiple images
    if os.path.exists(mask_dir):
        jpgs = [f for f in os.listdir(mask_dir) if f.lower().endswith('.jpg')]
        if len(jpgs) > 1:
            print("WARNING: Multiple JPGs found in mask directory!")
            for j in jpgs:
                print(f" - {j}")
                
if __name__ == "__main__":
    for idx in [261, 706, 1278, 1094]: # Indices from the user's plot
        debug_mask(row_idx=idx)
