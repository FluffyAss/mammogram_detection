import os
import sys
import cv2
import torch
import numpy as np
import pandas as pd
from PIL import Image
from ultralytics import YOLO
# Add project root to path BEFORE importing local modules
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.models.classifier import MammogramClassifier
from src.pipeline.predict_hybrid import HybridPredictor, CropClassifier
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PATCH_SIZE = 512



def generate_dense_heatmap(img_path, predictor: HybridPredictor, stride=128, threshold=0.55):
    """
    Scans the full image with a sliding window.
    For each window, it calls the XGBoost Hybrid model.
    Generates a heatmap of cancer probabilities.
    """
    if not os.path.exists(img_path):
        print(f"Error: Image {img_path} not found.")
        return None

    print(f"Loading {img_path}...")
    img = cv2.imread(img_path)
    if img is None:
        print("Error reading image.")
        return None
        
    h, w = img.shape[:2]
    # Check if image is smaller than PATCH_SIZE and pad it
    if h < PATCH_SIZE or w < PATCH_SIZE:
        pad_h = max(0, PATCH_SIZE - h)
        pad_w = max(0, PATCH_SIZE - w)
        img = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0,0,0))
        h, w = img.shape[:2]

    # Initialize a heatmap accumulator and a counter for averaging overlaps
    heatmap_acc = np.zeros((h, w), dtype=np.float32)
    count_map = np.zeros((h, w), dtype=np.float32)
    
    # We will also keep track of the YOLO boxes for drawing later
    yolo_boxes = []

    print(f"Scanning image {w}x{h} with stride {stride}...")
    
    # 1. Quick breast mask to skip empty background areas and speed up
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    breast_mask = np.zeros_like(gray)
    if contours:
         cv2.drawContours(breast_mask, [max(contours, key=cv2.contourArea)], -1, 255, -1)
    else:
         breast_mask[:] = 255

    # 2. Extract Full Image Features ONCE (optimization for ResNet Global)
    # The Global Classifier analyzes the *whole* image. We don't need to re-run it for every patch.
    print("Running Global Classifier on full image...")
    # Clean the image as the pipeline expects
    from src.utils.cleaning import clean_breast_mask
    cleaned_img = clean_breast_mask(img)
    if cleaned_img is None:
        cleaned_img = img

    full_tensor = predictor.transform_common(cv2.cvtColor(cleaned_img, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        full_out = predictor.full_classifier(full_tensor)
        full_prob = torch.softmax(full_out, dim=1)[0].cpu().numpy()

    # NEW: Run YOLO ONCE on the full image
    print("Running YOLO on full image for global context...")
    yolo_res = predictor.yolo(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), verbose=False, conf=0.15)[0]
    if len(yolo_res.boxes) > 0:
        for box in yolo_res.boxes:
            bx1, by1, bx2, by2 = map(int, box.xyxy[0].cpu().numpy())
            
            bx1, by1 = max(0, bx1), max(0, by1)
            bx2, by2 = min(w, bx2), min(h, by2)
            if bx2 - bx1 < 10 or by2 - by1 < 10:
                continue
                
            crop_mal_prob = 0.0
            crop_ben_prob = 0.0
            crop = img[by1:by2, bx1:bx2]
            if crop.size > 0:
                crop_tensor = predictor.transform_crop(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    c_out = predictor.crop_classifier(crop_tensor)
                    c_probs = torch.softmax(c_out, dim=1)[0].cpu().numpy()
                crop_mal_prob = float(c_probs[1])
                crop_ben_prob = float(c_probs[0])
                
            yolo_boxes.append((bx1, by1, bx2, by2, crop_mal_prob, crop_ben_prob))

    # 3. Process Patches Dense
    total_patches = 0
    y_steps = range(0, h - PATCH_SIZE + 1, stride)
    if not y_steps and h >= PATCH_SIZE: y_steps = [0]
    
    x_steps = range(0, w - PATCH_SIZE + 1, stride)
    if not x_steps and w >= PATCH_SIZE: x_steps = [0]
    
    print(f"Evaluating approximately {len(list(y_steps)) * len(list(x_steps))} patches...")

    for y in y_steps:
        for x in x_steps:
            # Check center
            cy, cx = y + PATCH_SIZE//2, x + PATCH_SIZE//2
            if cy < h and cx < w and breast_mask[cy, cx] == 0:
                continue # Skip outside breast
                
            patch = img[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
            if patch.shape[0] != PATCH_SIZE or patch.shape[1] != PATCH_SIZE:
                 continue
                 
            # --- DenseNet strictly on the Patch Area ---
            patch_tensor = predictor.transform_crop(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                c_out = predictor.crop_classifier(patch_tensor)
                c_probs = torch.softmax(c_out, dim=1)[0].cpu().numpy()
            patch_mal_prob = float(c_probs[1])
            patch_ben_prob = float(c_probs[0])
            patch_norm_prob = float(c_probs[2])
            
            # Update heatmap using DenseNet's pure probability for this region
            # We don't use XGBoost for 512x512 patches because it expects whole-image (global) features
            heatmap_acc[y:y+PATCH_SIZE, x:x+PATCH_SIZE] += patch_mal_prob
            count_map[y:y+PATCH_SIZE, x:x+PATCH_SIZE] += 1
            total_patches += 1
            if total_patches % 50 == 0:
                print(f"Processed {total_patches} patches...")
                
    if count_map.max() == 0:
        print("No tissue patches found or evaluated.")
        return None, None, None
        
    # Average overlaps
    count_map[count_map == 0] = 1 # Avoid div by zero
    heatmap_avg = heatmap_acc / count_map
    
    # --- PROPER VISUALIZATION ---
    # 1. Base Image - use the original unmodified image 
    # to avoid distorting tissue details or artificially highlighting the background
    enhanced_bgr = img.copy()
    
    # We will draw on enhanced_bgr
    overlay = enhanced_bgr.copy()
    
    # 2. Build Colormap for Heatmap
    # Normalization: Map [0.4, 1.0] to [0, 1] for colors. 
    # This ensures a probability of 0.45 is cool (blue/green) and 0.9 is hot (red).
    # We do NOT use generic max()/min() stretching, as that makes weak spots look identical to strong spots.
    hm_norm = heatmap_avg.copy()
    
    # Threshold: Only show regions with DenseNet Malignancy > 0.40
    hm_norm[hm_norm < 0.40] = 0.0
    
    # Scale the remaining non-zero values [0.40, 1.0] -> [0, 1]
    hm_norm = np.clip(hm_norm, 0.40, 1.0)
    # The actual scaling:
    hm_norm = np.where(hm_norm >= 0.40, (hm_norm - 0.40) / 0.60, 0.0)
    
    # Smooth the heatmap grid boundaries
    hm_norm = cv2.GaussianBlur(hm_norm, (31, 31), 0)
    
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * hm_norm), cv2.COLORMAP_INFERNO)
    
    # 3. Blend Heatmap with Original Image
    # cleaned_img might have a slightly different shape due to padding/cropping in clean_breast_mask
    h_c, w_c = enhanced_bgr.shape[:2]
    if heatmap_colored.shape[:2] != (h_c, w_c):
        heatmap_colored = cv2.resize(heatmap_colored, (w_c, h_c))
        hm_norm_resized = cv2.resize(hm_norm, (w_c, h_c))
        breast_mask_res = cv2.resize(breast_mask, (w_c, h_c), interpolation=cv2.INTER_NEAREST)
    else:
        hm_norm_resized = hm_norm
        breast_mask_res = breast_mask
        
    # Only blend where heatmap has some "heat" AND where there is actual breast tissue
    mask_to_color = (hm_norm_resized > 0) & (breast_mask_res > 0)
    
    # Fixed Alpha blending for the colored region
    alpha = 0.4 # 40% Heatmap color, 60% tissue texture
    blended_all = cv2.addWeighted(enhanced_bgr, 1 - alpha, heatmap_colored, alpha, 0)
    
    # Only apply the heatmap where there is actual heat (keep the rest unchanged)
    mask_3d = np.repeat(mask_to_color[:, :, np.newaxis], 3, axis=2)
    overlay = np.where(mask_3d, blended_all, enhanced_bgr)

    # 4. Filter YOLO Boxes with NMS before drawing
    filtered_boxes_to_draw = []
    if yolo_boxes:
        nms_boxes = []
        nms_scores = []
        for bx1, by1, bx2, by2, mal, ben in yolo_boxes:
            nms_boxes.append([float(bx1), float(by1), float(bx2 - bx1), float(by2 - by1)])
            # We use the maximum of Malignant/Benign crop probability as the score for NMS
            # so we keep the box with the most confident tumor classification
            nms_scores.append(float(max(mal, ben)))
            
        # Overlap threshold (IoU) 0.2 is very strict: if boxes overlap by 20%, delete the weaker one
        indices = cv2.dnn.NMSBoxes(nms_boxes, nms_scores, score_threshold=0.0, nms_threshold=0.2)
        
        if len(indices) > 0:
            for idx in indices.flatten():
                filtered_boxes_to_draw.append(yolo_boxes[idx])
                
    h, w = img.shape[:2]
    font_scale = max(0.5, h / 1600.0)
    thickness = max(1, int(h / 800.0))
    
    for bx1, by1, bx2, by2, mal, ben in filtered_boxes_to_draw:
         # Red for highly suspicious, Green for low
         color = (0, 0, 255) if mal > 0.6 else (0, 255, 0)
         if mal > 0.6 or ben > 0.8:
             cv2.rectangle(overlay, (bx1, by1), (bx2, by2), color, thickness * 2)
             cv2.putText(overlay, f"YOLO Mal: {mal:.2f}", (bx1, by1-10), 
                         cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.8, color, thickness)
         
    # 5. Add Legend/Info    
    y_offset = int(100 * font_scale) + 50 # Shifted down slightly from top
    cv2.putText(overlay, "HYBRID HEATMAP (DenseNet + YOLO + ResNet + XGBoost)", (50, y_offset), 
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)
    y_offset += int(60 * font_scale) + 20
    
    # Global ResNet Scores
    g_norm = full_prob[2]
    g_ben = full_prob[0]
    g_mal = full_prob[1]
    cv2.putText(overlay, f"[ResNet] Global Risk: Mal {g_mal:.2f} | Ben {g_ben:.2f} | Norm {g_norm:.2f}", (50, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.8, (200, 200, 200), thickness)
    y_offset += int(60 * font_scale) + 20
    
    # Highest Patch Scores
    max_yolo = max([b[4] for b in yolo_boxes]) if yolo_boxes else 0.0
    cv2.putText(overlay, f"[YOLO+DenseNet] Max Local Risk: {max_yolo:.2f}", (50, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.8, (200, 200, 200), thickness)
    
    y_offset += int(50 * font_scale) + 20 
    cv2.putText(overlay, "Red Box = YOLO Malignant (Conf > 0.45)", (50, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.45, (0, 0, 255), thickness)
    y_offset += int(40 * font_scale) + 15
    cv2.putText(overlay, "Green Box = YOLO Benign (Conf > 0.60)", (50, y_offset), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.45, (0, 255, 0), thickness)
    y_offset += int(40 * font_scale) + 15
    cv2.putText(overlay, "Inferno Heat = DenseNet Prob > 0.40", (50, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.45, (0, 255, 255), thickness)

    max_yolo = max([b[4] for b in yolo_boxes]) if yolo_boxes else 0.0
    return overlay, heatmap_avg, max_yolo

if __name__ == "__main__":
    print("=== Hybrid Prediction Dense Heatmap ===")
    import random
    import glob
    import pandas as pd
    
    # 1. Init Predictor
    predictor = HybridPredictor(model_type='clean')
    
    # 2. Load DDSM Test Sets CSVs to find Malignant images
    csv_dir = os.path.join(project_root, "data", "raw", "cbis-ddsm", "csv")
    csv_files = glob.glob(os.path.join(csv_dir, "*test_set*.csv"))
    dfs = [pd.read_csv(f) for f in csv_files]
    meta_df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    
    while True:
        # 3. CLI Selection
        print("\n" + "="*40)
        print("Select Demo Target:")
        print("1: Malignant (Cancerous)")
        print("2: Benign (Non-cancerous tumor)")
        print("3: Normal (Completely healthy)")
        print("q: Quit")
        print("="*40)
        
        choice = input("Enter choice (1/2/3/q) [default 1]: ").strip().lower()
        if choice in ['q', 'quit', 'exit']:
            print("Exiting...")
            break
            
        target_type = "MALIGNANT"
        if choice == '2': target_type = "BENIGN"
        elif choice == '3': target_type = "NORMAL"

        raw_dir = os.path.join(project_root, "data", "raw", "cbis-ddsm", "jpeg")
        
        all_jpegs = []
        
        # Fast path for explicit Normal directory
        if target_type == "NORMAL":
            norm_dir = os.path.join(project_root, "data", "raw", "cbis-ddsm", "normal_cases")
            if os.path.exists(norm_dir):
                for f in glob.glob(os.path.join(norm_dir, "*.jpg")) + glob.glob(os.path.join(norm_dir, "*.png")):
                    if os.path.getsize(f) > 50_000:
                        all_jpegs.append((f, "NORMAL"))
                        
        # Standard DDSM Directory Search
        if not all_jpegs and os.path.exists(raw_dir):
            if target_type == "NORMAL":
                print("\n[!] WARNING: The standard CBIS-DDSM dataset DOES NOT contain 'Normal' (Healthy) patients.")
                print("[!] All images in CBIS-DDSM have either Benign or Malignant tumors.")
                print(f"[!] To test a Normal image, please place healthy mammograms in: {os.path.join(project_root, 'data', 'raw', 'cbis-ddsm', 'normal_cases')}")
                continue
                
            for root, _, files in os.walk(raw_dir):
                jpg_files = [f for f in files if f.lower().endswith('.jpg')]
                if not jpg_files:
                    continue
                    
                # To avoid selecting binary masks or small crops, we strictly pick the LARGEST file in the folder
                best_file = max(jpg_files, key=lambda x: os.path.getsize(os.path.join(root, x)))
                filepath = os.path.join(root, best_file)
                
                if os.path.getsize(filepath) > 100_000:
                    uid = os.path.basename(root)
                    
                    if not meta_df.empty:
                        # Enforce that this UID belongs to a FULL image ('image file path'), not an ROI mask
                        matching_rows = meta_df[meta_df['image file path'].str.contains(uid, na=False)]
                        if not matching_rows.empty:
                            paths_upper = matching_rows['pathology'].str.upper().values
                            if target_type == "MALIGNANT" and any('MALIGNANT' in p for p in paths_upper):
                                all_jpegs.append((filepath, 'MALIGNANT'))
                            elif target_type == "BENIGN" and any('BENIGN' in p for p in paths_upper):
                                all_jpegs.append((filepath, 'BENIGN'))
                                        
        if not all_jpegs:
            print(f"Error: Could not find any original {target_type} images.")
            continue
            
        random_img_path, ground_truth = random.choice(all_jpegs)
        print(f"\n[DEMO] Selected Random Image: {random_img_path}")
        print(f"[DEMO] Ground Truth Diagnosis: {ground_truth}")
        print("\n[DEMO] Extracting EXACT GLOBAL PREDICTION via predict_hybrid.py...")
        global_result = predictor.predict(random_img_path)
        if global_result:
            final_score = global_result.get('final_malignancy', 0.0)
            g_probs = global_result.get('full_probs', {'malignant':0, 'benign':0, 'normal':0})
            g_m = float(g_probs.get('malignant', 0.0))
            g_b = float(g_probs.get('benign', 0.0))
            g_n = float(g_probs.get('normal', 0.0))
        else:
            final_score, g_m, g_b, g_n = 0.0, 0.0, 0.0, 0.0
            
        print(f"\n[DEMO] Generating Heatmap overlay via DenseNet sliding window...")
        output_img, raw_heatmap, max_y = generate_dense_heatmap(random_img_path, predictor, stride=128)
        
        if output_img is not None:
            # 1. Save the pristine original image for comparison
            pure_img = cv2.imread(random_img_path)
            out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hybrid_dense_heatmap_demo.jpg")
            pure_out_path = out_path.replace(".jpg", "_original.jpg")
            cv2.imwrite(pure_out_path, pure_img)
            print(f"Saved Original Image to: {pure_out_path}")
            
            # 2. Add dynamic font scaling for the heatmap version
            h = output_img.shape[0]
            # Bounded font scaling: ensure it is always readable but never absurdly large
            font_scale = min(1.5, max(0.35, h / 3500.0))
            thick = min(3, max(1, int(h / 1500.0)))
            
        
        # We do not draw Global ResNet/YOLO text inside `generate_dense_heatmap` because
        # those values are globally computed now. We will draw them here in `__main__`
        if output_img is not None:
            h = output_img.shape[0]
            font_scale = min(1.5, max(0.35, h / 3500.0))
            thick = min(3, max(1, int(h / 1500.0)))
            
            # --- DRAW FINAL VERDICT ON BOTTOM LEFT ---
            final_verdict = "MALIGNANT" if final_score >= 0.50 else ("BENIGN" if final_score >= 0.3 else "NORMAL")
            pred_text = f"Final Pred: {final_verdict} (Risk: {final_score:.2f})"
            gt_text = f"Ground Truth: {ground_truth}"
            
            line2_y = h - 50
            line1_y = line2_y - int(100 * font_scale * 1.5) - 30
            
            cv2.putText(output_img, pred_text, (50, line1_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 1.5, (0, 165, 255), thick * 2)
            cv2.putText(output_img, gt_text, (50, line2_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 1.5, (0, 255, 0), thick * 2)
            
            out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hybrid_dense_heatmap_demo.jpg")
            cv2.imwrite(out_path, output_img)
            print(f"Saved Heatmap Demo to: {out_path}")
            
            # Also save the raw heatmap for debugging
            heatmap_vis = cv2.applyColorMap(np.uint8(255 * raw_heatmap), cv2.COLORMAP_JET)
            cv2.imwrite(out_path.replace(".jpg", "_raw.jpg"), heatmap_vis)
