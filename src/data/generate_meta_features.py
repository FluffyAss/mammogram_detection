import os
import sys
import pandas as pd
import numpy as np
from tqdm import tqdm
import torch

# Add project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.utils.config import PROCESSED_DATA_DIR, DDSM_RAW_DIR
from src.pipeline.predict_hybrid import HybridPredictor, load_all_metadata

def generate_meta_dataset():
    print("Initializing Models for Feature Extraction...")
    predictor = HybridPredictor()
    
    print("\nLoading DDSM Metadata...")
    df = load_all_metadata()
    if df.empty:
        print("Error: No metadata found.")
        return
        
    features = []
    skipped = 0
    jpeg_root = os.path.join(DDSM_RAW_DIR, 'jpeg')
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Extracting Features"):
        try:
            # 1. Resolve image path
            img_path_raw = row['image file path']
            img_uid = img_path_raw.strip().split('/')[2]
            img_dir = os.path.join(jpeg_root, img_uid)
            
            if not os.path.exists(img_dir):
                skipped += 1
                continue
                
            subfiles = [f for f in os.listdir(img_dir) if f.lower().endswith('.jpg')]
            if not subfiles:
                skipped += 1
                continue
                
            # Simplest heuristic: largest file is likely the full mammogram
            best_img = max([os.path.join(img_dir, f) for f in subfiles], key=os.path.getsize)
            
            # 2. Determine Target Label
            pathology = row['pathology']
            target = 1 if 'MALIGNANT' in pathology else 0 # 0 = Benign/Normal, 1 = Malignant
            
            # 3. Predict without visuals/printing
            res = predictor.predict(best_img, verbose=False)
            if not res:
                skipped += 1
                continue
                
            # 4. Extract Features
            g_norm = res['full_probs']['normal']
            g_ben  = res['full_probs']['benign']
            g_mal  = res['full_probs']['malignant']
            
            dets = res['detections']
            y_boxes = len(dets)
            y_max_conf = max([d['yolo_conf'] for d in dets]) if dets else 0.0
            
            # YOLO features
            max_bbox_area = max([d['area_ratio'] for d in dets]) if dets else 0.0
            
            # Local DenseNet Features (Sliding Window over entire image!)
            l_max_mal  = res.get('l_max_mal', 0.0)
            l_max_ben  = res.get('l_max_ben', 0.0)
            l_max_norm = res.get('l_max_norm', 0.0)
            l_mean_norm = res.get('l_mean_norm', 0.0)
            l_mean_mal = res.get('l_mean_mal', 0.0)
            
            features.append({
                'patient_id': row['patient_id'],
                'image_view': row['image view'],
                'pathology': pathology,
                'g_norm': g_norm,
                'g_ben': g_ben,
                'g_mal': g_mal,
                'y_boxes': y_boxes,
                'y_max_conf': y_max_conf,
                'l_max_mal': l_max_mal,
                'l_mean_mal': l_mean_mal,
                'max_bbox_area': max_bbox_area,
                'l_max_ben': l_max_ben,
                'l_max_norm': l_max_norm,
                'l_mean_norm': l_mean_norm,
                'target': target
            })
            
        except Exception as e:
            # print(f"Error processing row {idx}: {e}")
            skipped += 1
            continue
            
            
    # --- ADD NORMAL CASES TO TRAINING SET ---
    print("\nExtracting Features from NORMAL (Healthy) Images...")
    normal_root = os.path.join(DDSM_RAW_DIR, 'normal_cases')
    if os.path.exists(normal_root):
        import glob
        normal_files = glob.glob(os.path.join(normal_root, "*.jpg")) + glob.glob(os.path.join(normal_root, "*.png"))
        
        # To balance the dataset slightly (since there are thousands of normal cases and only ~1200 malignant in DDSM train)
        # We will take all of them, XGBoost scale_pos_weight will handle the imbalance
        for img_file in tqdm(normal_files, desc="Normal Images"):
            try:
                res = predictor.predict(img_file, verbose=False)
                if not res:
                    skipped += 1
                    continue
                
                # Extract Features
                g_norm = res['full_probs']['normal']
                g_ben  = res['full_probs']['benign']
                g_mal  = res['full_probs']['malignant']
                
                dets = res['detections']
                y_boxes = len(dets)
                y_max_conf = max([d['yolo_conf'] for d in dets]) if dets else 0.0
                max_bbox_area = max([d['area_ratio'] for d in dets]) if dets else 0.0
                
                l_max_ben = res.get('l_max_ben', 0.0)
                l_max_norm = res.get('l_max_norm', 0.0)
                l_mean_norm = res.get('l_mean_norm', 0.0)
                l_max_mal = res.get('l_max_mal', 0.0)
                l_mean_mal = res.get('l_mean_mal', 0.0)
                
                features.append({
                    'patient_id': 'NORMAL_' + os.path.basename(img_file).split('.')[0],
                    'image_view': 'UNKNOWN',
                    'pathology': 'NORMAL',
                    'g_norm': g_norm,
                    'g_ben': g_ben,
                    'g_mal': g_mal,
                    'y_boxes': y_boxes,
                    'y_max_conf': y_max_conf,
                    'l_max_mal': l_max_mal,
                    'l_mean_mal': l_mean_mal,
                    'max_bbox_area': max_bbox_area,
                    'l_max_ben': l_max_ben,
                    'l_max_norm': l_max_norm,
                    'l_mean_norm': l_mean_norm,
                    'target': 0 # 0 = Non-Malignant (Healthy)
                })
            except Exception as e:
                skipped += 1
                continue
    else:
        print("[!] No 'normal_cases' directory found. Skipping normal extraction.")

    if features:
        out_df = pd.DataFrame(features)
        out_path = os.path.join(PROCESSED_DATA_DIR, 'meta_features.csv')
        out_df.to_csv(out_path, index=False)
        print(f"\nExtraction complete! Saved {len(out_df)} records to: {out_path}")
        print(f"Skipped/Missing entries: {skipped}")
    else:
        print("\nNo features extracted.")

if __name__ == "__main__":
    generate_meta_dataset()
