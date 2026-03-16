import os
import cv2
import pandas as pd
import numpy as np
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
from src.data.datasets.ddsm import CBISDDSMDataset
from src.utils.config import DDSM_RAW_DIR, PROCESSED_DATA_DIR, DDSM_META_FILE
from src.utils.cleaning import clean_breast_mask
import shutil

# Configuration
PATCH_SIZE = 512
STRIDE = 256
MIN_TISSUE_RATIO = 0.2  # Keep patch if >20% isn't black
IoU_THRESHOLD = 0.1     # If patch overlaps mask > 10%, it's Positive
OUTPUT_DIR = os.path.join(PROCESSED_DATA_DIR, 'patches')

def get_mask_from_row(row, jpeg_root):
    """Load Ground Truth Mask for a given metadata row."""
    try:
        mask_path_raw = row['ROI mask file path']
        mask_uid = mask_path_raw.strip().split('/')[2]
        mask_dir = os.path.join(jpeg_root, mask_uid)
        
        if os.path.exists(mask_dir):
            subfiles = [f for f in os.listdir(mask_dir) if f.lower().endswith('.jpg')]
            if subfiles:
                # Find best mask (heuristic: fewer unique values = binary mask)
                best_f, best_val = None, 256
                for sf in subfiles:
                    path = os.path.join(mask_dir, sf)
                    tmp = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                    if tmp is None: continue
                    uv = len(np.unique(tmp))
                    if uv < best_val:
                        best_val = uv
                        best_f = path
                
                if best_f:
                    return cv2.imread(best_f, cv2.IMREAD_GRAYSCALE)
    except:
        pass
    return None

def process_one_image(args):
    """Process a single image: Clean -> Extract Patches -> Save."""
    row, split_name = args
    row_idx = row.name
    
    img_path = row['image file path']
    img_uid = img_path.strip().split('/')[2]
    jpeg_root = os.path.join(DDSM_RAW_DIR, 'jpeg')
    img_dir = os.path.join(jpeg_root, img_uid)
    
    if not os.path.exists(img_dir): return 0
    
    # Load Image
    subfiles = [f for f in os.listdir(img_dir) if f.lower().endswith('.jpg')]
    if not subfiles: return 0
    img_full_path = max([os.path.join(img_dir, f) for f in subfiles], key=os.path.getsize)
    
    img = cv2.imread(img_full_path)
    if img is None: return 0
    
    # Load Mask
    mask = get_mask_from_row(row, jpeg_root)
    
    # Clean (Crop to breast area)
    try:
        if mask is not None:
            # Resize mask to match image if needed (sometimes DDSM masks are different size?)
            if mask.shape != img.shape[:2]:
                mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            cleaned_img, cleaned_mask = clean_breast_mask(img, mask)
        else:
            cleaned_img = clean_breast_mask(img)
            cleaned_mask = None
            
        if cleaned_img is None or cleaned_img.size == 0: return 0
    except:
        return 0

    h, w = cleaned_img.shape[:2]
    
    # Sliding Window
    patches_generated = 0
    
    for y in range(0, h, STRIDE):
        for x in range(0, w, STRIDE):
            # Coordinates
            x1, y1 = x, y
            x2, y2 = x + PATCH_SIZE, y + PATCH_SIZE
            
            # Pad if needed (at edges)
            if x2 > w or y2 > h:
                # Option A: Skip
                # Option B: Pad
                # Let's Pad with black
                patch_img = np.zeros((PATCH_SIZE, PATCH_SIZE, 3), dtype=np.uint8)
                patch_mask = np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
                
                valid_w = min(PATCH_SIZE, w - x1)
                valid_h = min(PATCH_SIZE, h - y1)
                
                source = cleaned_img[y1:y1+valid_h, x1:x1+valid_w]
                patch_img[:valid_h, :valid_w] = source
                
                if cleaned_mask is not None:
                    source_mask = cleaned_mask[y1:y1+valid_h, x1:x1+valid_w]
                    patch_mask[:valid_h, :valid_w] = source_mask
            else:
                patch_img = cleaned_img[y1:y2, x1:x2]
                if cleaned_mask is not None:
                    patch_mask = cleaned_mask[y1:y2, x1:x2]
                else:
                    patch_mask = None
            
            # Check Tissue Content (ignore background)
            gray_patch = cv2.cvtColor(patch_img, cv2.COLOR_BGR2GRAY)
            # Threshold > 15 is tissue
            tissue_pixels = np.count_nonzero(gray_patch > 15)
            tissue_ratio = tissue_pixels / (PATCH_SIZE * PATCH_SIZE)
            
            if tissue_ratio < MIN_TISSUE_RATIO:
                continue
                
            # Determine Label
            label_name = 'normal' # Default
            yolo_bboxes = []
            
            if patch_mask is not None:
                # Check overlap
                # Mask > 0 means ROI
                roi_pixels = np.count_nonzero(patch_mask > 0)
                roi_ratio = roi_pixels / (PATCH_SIZE * PATCH_SIZE)
                
                if roi_ratio > IoU_THRESHOLD:
                    # Positive Patch
                    if 'MALIGNANT' in row['pathology']:
                        label_name = 'malignant'
                    else:
                        label_name = 'benign'
                    
                    # YOLO BBox (from Mask)
                    # FIX: Merge nearby calcifications into larger ROIs
                    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 20))
                    closed_mask = cv2.morphologyEx(patch_mask, cv2.MORPH_CLOSE, kernel)
                    
                    # Find contour of mask in patch coordinates
                    contours, _ = cv2.findContours(closed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if contours:
                        for cnt in contours:
                            if cv2.contourArea(cnt) < 50: continue # Filter noise
                            bx, by, bw, bh = cv2.boundingRect(cnt)
                            # Normalize for YOLO (x_center, y_center, w, h)
                            xc = (bx + bw/2) / PATCH_SIZE
                            yc = (by + bh/2) / PATCH_SIZE
                            wn = bw / PATCH_SIZE
                            hn = bh / PATCH_SIZE
                            yolo_bboxes.append(f"0 {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}") # Class 0 for Lesion
            
            # Save Classifier Patch
            save_name = f"{row['patient_id']}_{row['left or right breast']}_{row['image view']}_{y}_{x}.jpg"
            cls_dir = os.path.join(OUTPUT_DIR, 'classifier', split_name, label_name)
            os.makedirs(cls_dir, exist_ok=True)
            cv2.imwrite(os.path.join(cls_dir, save_name), patch_img)
            
            # Save YOLO Patch (Unsplit for now, or unified?)
            # YOLO expects Flat structure: images/train, labels/train
            # We can symlink or just copy? Let's save copy to 'yolo' folder.
            if yolo_bboxes:
                yolo_img_dir = os.path.join(OUTPUT_DIR, 'yolo', 'images', split_name)
                yolo_lbl_dir = os.path.join(OUTPUT_DIR, 'yolo', 'labels', split_name)
                os.makedirs(yolo_img_dir, exist_ok=True)
                os.makedirs(yolo_lbl_dir, exist_ok=True)
                
                cv2.imwrite(os.path.join(yolo_img_dir, save_name), patch_img)
                with open(os.path.join(yolo_lbl_dir, save_name.replace('.jpg', '.txt')), 'w') as f:
                    f.write("\n".join(yolo_bboxes))
            
            patches_generated += 1
            
    return patches_generated

def main():
    if os.path.exists(OUTPUT_DIR):
        print("Removing existing patches...")
        shutil.rmtree(OUTPUT_DIR)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Load Metadata
    print("Loading Metadata...")
    csv_dir = os.path.dirname(DDSM_META_FILE)
    
    # TRAIN
    train_files = ['mass_case_description_train_set.csv', 'calc_case_description_train_set.csv']
    dfs_train = []
    for f in train_files:
        p = os.path.join(csv_dir, f)
        if os.path.exists(p): dfs_train.append(pd.read_csv(p))
    df_train = pd.concat(dfs_train, ignore_index=True) if dfs_train else pd.DataFrame()
    
    # TEST
    test_files = ['mass_case_description_test_set.csv', 'calc_case_description_test_set.csv']
    dfs_test = []
    for f in test_files:
        p = os.path.join(csv_dir, f)
        if os.path.exists(p): dfs_test.append(pd.read_csv(p))
    df_test = pd.concat(dfs_test, ignore_index=True) if dfs_test else pd.DataFrame()
    
    # Process
    if not df_train.empty:
        task_args = [(row, 'train') for _, row in df_train.iterrows()]
        print(f"Processing Train Set ({len(task_args)} images)...")
        # Just use Loop for debugging first? No, use pool for speed.
        max_workers = os.cpu_count() or 4
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            res = list(tqdm(executor.map(process_one_image, task_args), total=len(task_args)))
        print(f"Train Patches generated: {sum(res)}")
        
    if not df_test.empty:
        task_args = [(row, 'test') for _, row in df_test.iterrows()]
        print(f"Processing Test Set ({len(task_args)} images)...")
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            res = list(tqdm(executor.map(process_one_image, task_args), total=len(task_args)))
        print(f"Test Patches generated: {sum(res)}")
        
    print("Done. Check", OUTPUT_DIR)

if __name__ == "__main__":
    main()
