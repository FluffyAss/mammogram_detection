import os
import sys
import pandas as pd
import numpy as np
import cv2

# Add project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.pipeline.predict_hybrid import HybridPredictor, load_all_metadata, DDSM_RAW_DIR, visualize_result

def run_error_analysis():
    print("Initializing HybridPredictor for Error Analysis...")
    predictor = HybridPredictor(model_type='clean', use_meta=True)
    
    csv_path = 'false_negatives.csv'
    if not os.path.exists(csv_path):
        print(f"File {csv_path} not found. Please run tune_threshold.py first.")
        return

    df_fn = pd.read_csv(csv_path)
    print(f"Loaded {len(df_fn)} False Negative cases.")
    
    # We will pick top 10 worst cases (where predicted_prob is lowest but it's cancer)
    df_worst = df_fn.sort_values(by='predicted_prob', ascending=True).head(10)
    
    print("\n--- Analyzing Top 10 Worst Misses ---")
    
    output_dir = "error_analysis_results"
    os.makedirs(output_dir, exist_ok=True)
    
    # Needs full metadata for GT Mask
    ddsm_metadata = load_all_metadata()

    for idx, row in df_worst.iterrows():
        img_path = row['image_path']
        prob = row['predicted_prob']
        
        print(f"\nProcessing {img_path} (Predicted Score: {prob:.3f})")
        
        try:
            # Predict (to get Grad-CAM and YOLO bounding boxes)
            # We enforce Grad-CAM generation even if score < 0.5 for error analysis
            
            # Temporarily monkey patch predict method to force Grad-CAM
            # The original code only triggers if prob > 0.5. We override for this run.
            img_bgr = cv2.imread(img_path)
            if img_bgr is None:
                continue
                
            res = predictor.predict(img_path, verbose=False)
            
            # Force Grad-CAM if not generated
            if res and res.get('heatmap') is None:
                print("Forcing Grad-CAM generation for Error Analysis...")
                import torch
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                from src.utils.cleaning import clean_breast_mask
                cleaned_img = clean_breast_mask(img_bgr)
                if cleaned_img is not None:
                    cleaned_rgb = cv2.cvtColor(cleaned_img, cv2.COLOR_BGR2RGB)
                else:
                    cleaned_rgb = img_rgb
                
                full_input = predictor.transform_common(cleaned_rgb).unsqueeze(0).to(predictor.device)
                with torch.enable_grad():
                     full_input.requires_grad = True
                     res['heatmap'] = predictor.generate_heatmap(full_input, target_class_idx=1) # Malignant
            
            if res:
                # GT Lookup
                gt_mask = None
                parent_dir = os.path.basename(os.path.dirname(img_path))
                matches = ddsm_metadata[ddsm_metadata['image file path'].str.contains(parent_dir, na=False)]
                
                if not matches.empty:
                    meta_row = matches.iloc[0]
                    mask_path_raw = meta_row['ROI mask file path']
                    mask_uid = mask_path_raw.strip().split('/')[2]
                    mask_dir = os.path.join(DDSM_RAW_DIR, 'jpeg', mask_uid)
                    
                    if os.path.exists(mask_dir):
                         subfiles = [f for f in os.listdir(mask_dir) if f.lower().endswith('.jpg')]
                         if subfiles:
                             # Heuristic for binary mask
                             best_f, best_val = mask_dir + "/" + subfiles[0], 256
                             for sf in subfiles:
                                 tmp = cv2.imread(os.path.join(mask_dir, sf), cv2.IMREAD_GRAYSCALE)
                                 uv = len(np.unique(tmp)) if tmp is not None else 256
                                 if uv < best_val:
                                     best_val = uv
                                     best_f = os.path.join(mask_dir, sf)
                             
                             gt_mask = cv2.imread(best_f, cv2.IMREAD_GRAYSCALE)
                
                # Save Result
                filename = f"FN_case_{idx}_prob_{prob:.2f}.png"
                save_path = os.path.join(output_dir, filename)
                visualize_result(res, save_path=save_path, gt_mask=gt_mask)
                print(f"Saved to {save_path}")
                
        except Exception as e:
            print(f"Error processing {img_path}: {e}")

    print("\nError analysis complete!")

if __name__ == "__main__":
    run_error_analysis()
