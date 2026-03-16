import os
import pandas as pd
import cv2
import numpy as np
import sys
from tqdm import tqdm

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.utils.config import DDSM_RAW_DIR, PROCESSED_DATA_DIR, DDSM_META_FILE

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
            # Read small (thumbnail not reliable for unique count)
            img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            if img is None: continue
            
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

def prepare_crops_dataset():
    print("Starting Crop Dataset Preparation...")
    meta_path = DDSM_META_FILE
    if not os.path.exists(meta_path):
        print(f"Error: Metadata not found at {meta_path}")
        return

    df = pd.read_csv(meta_path)
    print(f"Loaded {len(df)} records.")

    # Output Structure (Patient-Aware Split, 3 Classes)
    crops_root = os.path.join(PROCESSED_DATA_DIR, 'crops_dataset')
    
    classes_list = ['BENIGN', 'MALIGNANT', 'NORMAL']
    for split in ['train', 'test']:
        for cls in classes_list:
            os.makedirs(os.path.join(crops_root, split, cls), exist_ok=True)

    processed_count = 0
    skipped_count = 0
    
    # Track patients to ensure deterministic split if re-run
    # We will use a simple hash of the patient_id to decide train/test
    # This ensures all images of 'P_00001' always go to train, and 'P_00015' always to test.
    
    jpeg_root = os.path.join(DDSM_RAW_DIR, 'jpeg')

    for idx, row in tqdm(df.iterrows(), total=len(df)):
        try:
            # 1. Image Paths & Patient ID
            img_path_raw = row['image file path']
            mask_path_raw = row['ROI mask file path']
            patient_id = row['patient_id']
            
            # Use hash of patient_id for 80/20 split
            # hash() is not perfectly stable across Python runs, so we use a simple string logic
            # e.g., sum of ascii chars modulo 10
            pid_hash = sum(ord(c) for c in str(patient_id))
            split_dir = 'train' if (pid_hash % 10) < 8 else 'test'
            
            # Extract UID folders
            img_uid = img_path_raw.strip().split('/')[2]
            mask_uid = mask_path_raw.strip().split('/')[2]
            
            img_dir = os.path.join(jpeg_root, img_uid)
            mask_dir = os.path.join(jpeg_root, mask_uid)
            
            img_path = find_first_image(img_dir)
            mask_path = find_first_image(mask_dir)
            
            if not img_path or not mask_path:
                skipped_count += 1
                continue
                
            # 2. Read Images
            img = cv2.imread(img_path) # Read as BGR (for classifier)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            
            if img is None or mask is None:
                skipped_count += 1
                continue
                
            # Resize mask to match image if needed (should match, but safety check)
            if img.shape[:2] != mask.shape[:2]:
                mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

            # 3. Find Bounding Box form Mask
            _, thresh = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                skipped_count += 1
                continue
                
            c = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(c)
            
            # Filter huge boxes (same logic as YOLO prep)
            area_ratio = (w * h) / (img.shape[0] * img.shape[1])
            if area_ratio > 0.15:
                # print(f"Skipping Huge Mask ({area_ratio:.2f})")
                skipped_count += 1
                continue
                
            if area_ratio < 0.00005:
                # print(f"Skipping Tiny Mask ({area_ratio:.5f})")
                skipped_count += 1
                continue

            # 4. Crop with Padding (Context)
            pad_w = int(w * 0.1) # 10% padding
            pad_h = int(h * 0.1)
            
            x1 = max(0, x - pad_w)
            y1 = max(0, y - pad_h)
            x2 = min(img.shape[1], x + w + pad_w)
            y2 = min(img.shape[0], y + h + pad_h)
            
            crop = img[y1:y2, x1:x2]
            
            if crop.size == 0:
                skipped_count += 1
                continue

            # 5. Extract a NORMAL (Healthy) Crop from the same image
            # We want the network to see healthy breast tissue so it doesn't 
            # predict "tumor" on every sliding window step.
            normal_crop = None
            for _ in range(50): # Try 50 times to find a valid random patch
                rx = np.random.randint(0, max(1, img.shape[1] - w))
                ry = np.random.randint(0, max(1, img.shape[0] - h))
                
                # Check Intersection over Union (IoU) with the tumor box
                # We want 0 intersection
                x_left = max(x, rx)
                y_top = max(y, ry)
                x_right = min(x + w, rx + w)
                y_bottom = min(y + h, ry + h)
                
                if x_right <= x_left or y_bottom <= y_top:
                    # No intersection!
                    candidate_crop = img[ry:ry+h, rx:rx+w]
                    
                    # Ensure candidate crop is actually breast tissue (not black background)
                    # Convert to grayscale and check mean intensity (> 20 avoids pure black)
                    if candidate_crop.size > 0:
                        gray_candidate = cv2.cvtColor(candidate_crop, cv2.COLOR_BGR2GRAY)
                        if np.mean(gray_candidate) > 20.0:
                            normal_crop = candidate_crop
                            break
                            
            # 6. Determine Classes and Save
            pathology = row['pathology']
            label_dir = 'BENIGN'
            if 'MALIGNANT' in pathology:
                label_dir = 'MALIGNANT'
            # BENIGN_WITHOUT_CALLBACK -> BENIGN
            
            # Save Tumor Crop
            save_name_tumor = f"{label_dir}_{patient_id}_{idx}.jpg"
            save_path_tumor = os.path.join(crops_root, split_dir, label_dir, save_name_tumor)
            cv2.imwrite(save_path_tumor, crop)
            processed_count += 1
            
            # Save Normal Crop (if found)
            if normal_crop is not None:
                save_name_normal = f"NORMAL_{patient_id}_{idx}.jpg"
                save_path_normal = os.path.join(crops_root, split_dir, 'NORMAL', save_name_normal)
                cv2.imwrite(save_path_normal, normal_crop)
                processed_count += 1
            
        except Exception as e:
            # print(f"Error: {e}")
            skipped_count += 1
            continue

    print(f"Done! Processed: {processed_count}, Skipped: {skipped_count}")
    print(f"Crops saved to {crops_root}")

if __name__ == "__main__":
    prepare_crops_dataset()
