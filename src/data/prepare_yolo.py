import os
import pandas as pd
import cv2
import numpy as np
import shutil
from tqdm import tqdm
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.utils.config import DDSM_RAW_DIR, PROCESSED_DATA_DIR, DDSM_META_FILE

def prepare_yolo_dataset():
    """
    Converts DDSM dataset (Images + Masks) into YOLOv8 format (Images + TXT Labels).
    YOLO Label Format: class_id x_center y_center width height (Normalized 0-1)
    """
    print("Starting YOLO Data Preparation...")
    
    # Define Output Paths
    yolo_root = os.path.join(PROCESSED_DATA_DIR, 'yolo_dataset')
    
    # Create directories
    for split in ['train', 'val']:
        os.makedirs(os.path.join(yolo_root, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(yolo_root, 'labels', split), exist_ok=True)
        
    # Validation split ratio (simple random split logic will be applied)
    VAL_RATIO = 0.2
    
    # Load Metadata using similar logic to DDSM Dataset class
    # We use DDSM_META_FILE which points to train set. 
    # Ideally should also process test set, but let's start with train.
    if not os.path.exists(DDSM_META_FILE):
        print(f"Error: Metadata file not found at {DDSM_META_FILE}")
        return

    df = pd.read_csv(DDSM_META_FILE)
    print(f"Found {len(df)} entries in metadata.")
    
    jpeg_root = os.path.join(DDSM_RAW_DIR, 'jpeg')
    
    processed_count = 0
    skipped_count = 0
    
    # Shuffle DF for random split
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        try:
            # --- 1. Locate Files (Reuse Logic) ---
            img_path_raw = row['image file path']
            img_files = img_path_raw.strip().split('/')
            if len(img_files) < 3: continue
            img_uid = img_files[2]
            
            mask_path_raw = row['ROI mask file path']
            mask_files = mask_path_raw.strip().split('/')
            if len(mask_files) < 3: continue
            mask_uid = mask_files[2]
            
            img_dir = os.path.join(jpeg_root, img_uid)
            mask_dir = os.path.join(jpeg_root, mask_uid)
            
            img_path = find_first_image(img_dir)
            mask_path = find_first_image(mask_dir)
            
            if not img_path or not mask_path:
                skipped_count += 1
                continue
                
            # --- 2. Process Image & Mask ---
            # Read images
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            
            if img is None or mask is None:
                skipped_count += 1
                continue

            # Resize to standard size (e.g., 640x640 for YOLO) or keep original?
            # YOLO handles resizing, but for consistency lets resize to 640x640 to save disk space
            # and speed up training.
            TARGET_SIZE = 640
            h_orig, w_orig = img.shape
            
            img_resized = cv2.resize(img, (TARGET_SIZE, TARGET_SIZE))
            mask_resized = cv2.resize(mask, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_NEAREST)
            
            # --- 3. Extract Bounding Box ---
            # Threshold mask to binary
            _, thresh = cv2.threshold(mask_resized, 127, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                # No mask found? Skip or treat as background (YOLO ignores empty txt files)
                # DDSM 'Mass-Training' should have masses.
                skipped_count += 1
                continue
                
            # Get largest contour (assume main lesion)
            c = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(c)
            
            # --- 4. Convert to YOLO Format ---
            # Format: class_id x_center y_center width height (Normalized)
            # Class 0 = Lesion
            
            x_center = (x + w / 2) / TARGET_SIZE
            y_center = (y + h / 2) / TARGET_SIZE
            width = w / TARGET_SIZE
            height = h / TARGET_SIZE
            
            # --- Filter by Area (Heuristic) ---
            # User requested skipping masks that cover > 5-10% of image (likely noise)
            # Use 15% as a conservative upper bound (0.15)
            # Use 0.05% as a lower bound for empty/tiny specks
            area_ratio = width * height
            
            if area_ratio > 0.15:
                # print(f"Skipping Large Mask (Ratio: {area_ratio:.2f}) at index {idx}")
                skipped_count += 1
                continue
                
            if area_ratio < 0.00005:
                # print(f"Skipping Tiny Mask (Ratio: {area_ratio:.5f}) at index {idx}")
                # Threshold ~20 pixels (4x5) at 640x640 resolution.
                # Keeps microcalcifications but removes single-pixel noise.
                skipped_count += 1
                continue
            
            # Safety Check
            if width <= 0 or height <= 0: continue
            
            yolo_line = f"0 {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n"
            
            # --- 5. Save Files ---
            # Deterministic split based on index
            split = 'train' if idx < (len(df) * (1 - VAL_RATIO)) else 'val'
            
            filename = f"ddsm_{idx}.jpg"
            txt_filename = f"ddsm_{idx}.txt"
            
            save_img_path = os.path.join(yolo_root, 'images', split, filename)
            save_lbl_path = os.path.join(yolo_root, 'labels', split, txt_filename)
            
            cv2.imwrite(save_img_path, img_resized)
            with open(save_lbl_path, 'w') as f:
                f.write(yolo_line)
                
            processed_count += 1
            
        except Exception as e:
            # print(f"Error processing row {idx}: {e}")
            skipped_count += 1
            continue

    print(f"Done! Processed: {processed_count}, Skipped: {skipped_count}")
    print(f"YOLO dataset saved to: {yolo_root}")
    
    # Create data.yaml for YOLO
    yaml_content = f"""
names:
- lesion
nc: 1
train: {os.path.join(yolo_root, 'images', 'train')}
val: {os.path.join(yolo_root, 'images', 'val')}
    """
    with open(os.path.join(yolo_root, 'data.yaml'), 'w') as f:
        f.write(yaml_content.strip())
    print("Created data.yaml")

def find_first_image(directory):
    """Finds the first .jpg file in the directory. Uses heuristics to prefer binary masks."""
    if not os.path.exists(directory):
        return None
    
    jpg_files = [os.path.join(directory, f) for f in os.listdir(directory) if f.lower().endswith('.jpg')]
    
    if not jpg_files:
        return None
        
    if len(jpg_files) == 1:
        return jpg_files[0]
        
    # If multiple files, heuristic: Find the one with fewest unique values (binary mask)
    candidates = []
    for f in jpg_files:
        try:
            # Read small (thumbnail load if possible, but cv2 needs full read)
            img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            if img is None: continue
            
            # Fast check: unique values?
            # A binary mask should have 1-2. A crop should have >50.
            unique_count = len(np.unique(img))
            candidates.append((f, unique_count))
        except Exception:
            continue
            
    if not candidates:
        return jpg_files[0] # Fallback
        
    # Sort by unique values ascending
    candidates.sort(key=lambda x: x[1])
    
    # Pick the one with fewest unique values (likely binary mask)
    best_file, best_unique = candidates[0]
    return best_file

if __name__ == "__main__":
    prepare_yolo_dataset()
