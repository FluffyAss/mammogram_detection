import os
import cv2
import pandas as pd
import numpy as np
from tqdm import tqdm
import torch

from src.utils.config import DDSM_META_FILE, DDSM_RAW_DIR, PROCESSED_DATA_DIR, IMG_SIZE

def prepare_cache():
    """
    Reads DDSM metadata, finds raw images, resizes them to IMG_SIZE (512x512),
    and saves them to PROCESSED_DATA_DIR/ddsm_cache.
    This eliminates CPU bottleneck during training.
    """
    print(f"Starting Offline Preprocessing...")
    print(f"Target Resolution: {IMG_SIZE}")
    
    # Setup cache directories
    cache_dir = os.path.join(PROCESSED_DATA_DIR, 'ddsm_cache')
    img_dir = os.path.join(cache_dir, 'images')
    mask_dir = os.path.join(cache_dir, 'masks')
    
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)
    
    # Load Metadata
    df = pd.read_csv(DDSM_META_FILE)
    jpeg_root = os.path.join(DDSM_RAW_DIR, 'jpeg')
    
    success_count = 0
    fail_count = 0
    
    print(f"Processing {len(df)} samples...")
    
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        try:
            # 1. Resolve Paths (Same logic as Dataset class)
            img_path_raw = row['image file path']
            mask_path_raw = row['ROI mask file path']
            
            # Extract UIDs to find folders
            img_uid = img_path_raw.strip().split('/')[2]
            mask_uid = mask_path_raw.strip().split('/')[2]
            
            img_folder = os.path.join(jpeg_root, img_uid)
            mask_folder = os.path.join(jpeg_root, mask_uid)
            
            # Find actual .jpg files
            img_real_path = find_first_image(img_folder)
            mask_real_path = find_first_image(mask_folder)
            
            if not img_real_path or not mask_real_path:
                fail_count += 1
                continue
                
            # 2. Load Images
            image = cv2.imread(img_real_path, cv2.IMREAD_GRAYSCALE)
            mask = cv2.imread(mask_real_path, cv2.IMREAD_GRAYSCALE)
            
            if image is None or mask is None:
                fail_count += 1
                continue
                
            # 3. Resize
            # Linear for Image, Nearest for Mask (to keep it 0 or 255)
            image_resized = cv2.resize(image, IMG_SIZE, interpolation=cv2.INTER_LINEAR)
            mask_resized = cv2.resize(mask, IMG_SIZE, interpolation=cv2.INTER_NEAREST)
            
            # 4. Save to Cache
            # Using PNG to prevent compression artifacts
            save_name = f"{idx}.png"
            cv2.imwrite(os.path.join(img_dir, save_name), image_resized)
            cv2.imwrite(os.path.join(mask_dir, save_name), mask_resized)
            
            success_count += 1
            
        except Exception as e:
            # print(f"Error on row {idx}: {e}")
            fail_count += 1
            
    print(f"Done. Processed: {success_count}, Failed/Skipped: {fail_count}")
    print(f"Cache location: {cache_dir}")

def find_first_image(directory):
    if not os.path.exists(directory):
        return None
    for fname in os.listdir(directory):
        if fname.lower().endswith('.jpg'):
            return os.path.join(directory, fname)
    return None

if __name__ == "__main__":
    prepare_cache()
