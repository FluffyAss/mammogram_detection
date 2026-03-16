import os
import sys
import cv2
import torch
import numpy as np
import glob
import random
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms, models
import torch.nn as nn
from ultralytics import YOLO

# Fix path to include project root for custom imports
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.append(project_root)

# Config
PATCH_SIZE = 512
STRIDE = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Transforms for ResNet (Must match training!)
test_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def load_models(project_root):
    """Load both YOLO and ResNet Classifier."""
    print("Loading models...")
    
    # 1. YOLO
    yolo_path = os.path.join(project_root, "src", "training", "runs", "detect", "ddsm_yolo_run", "weights", "best.pt")
    if not os.path.exists(yolo_path):
        detect_dir = os.path.join(project_root, "src", "training", "runs", "detect")
        if os.path.exists(detect_dir):
            runs = [os.path.join(detect_dir, d) for d in os.listdir(detect_dir) if os.path.isdir(os.path.join(detect_dir, d))]
            runs.sort(key=os.path.getmtime, reverse=True)
            for r in runs:
                p = os.path.join(r, "weights", "best.pt")
                if os.path.exists(p):
                    yolo_path = p
                    break
    
    print(f"YOLO: {yolo_path}")
    yolo_model = YOLO(yolo_path)

    # 2. ResNet Classifier
    cls_path = os.path.join(project_root, "data", "processed", "classifier_patches_best.pth")
    if not os.path.exists(cls_path):
         cls_path = os.path.join(project_root, "data", "processed", "patches", "classifier_patches_best.pth")
         
    print(f"Classifier: {cls_path}")
    
    resnet = models.resnet50(weights=None)
    resnet.fc = nn.Linear(resnet.fc.in_features, 3) # benign, malignant, normal
    resnet.load_state_dict(torch.load(cls_path, map_location=DEVICE))
    resnet.to(DEVICE)
    resnet.eval()
    
    return yolo_model, resnet

def find_random_mammogram_with_gt(root_dir):
    """
    Finds a random full mammogram image and attempts to locate its corresponding Ground Truth mask
    by matching Series UIDs from the CSV metadata.
    Returns: (img_path, mask_path, info_dict)
    """
    print(f"Scanning for images in {root_dir}...")
    all_images = glob.glob(os.path.join(root_dir, "**", "*.jpg"), recursive=True)
    
    if not all_images:
        print(f"No images found in {root_dir}")
        return None, None, {}

    random.shuffle(all_images)
    
    csv_paths = [
        os.path.join(root_dir, "data", "raw", "cbis-ddsm", "csv", "mass_case_description_test_set.csv"),
        os.path.join(root_dir, "data", "raw", "cbis-ddsm", "csv", "calc_case_description_test_set.csv")
    ]

    dfs = []
    for csv_path in csv_paths:
        if os.path.exists(csv_path):
            try:
                df = pd.read_csv(csv_path)
                if 'image file path' in df.columns:
                    dfs.append(df)
            except Exception as e:
                print(f"Error reading CSV {csv_path}: {e}")
    
    if not dfs:
        print("No valid CSVs found. Returning random image.")
        return all_images[0], None, {}

    metadata = pd.concat(dfs, ignore_index=True)
    
    selected_img = None
    selected_mask = None
    info = {}

    for img_path in all_images:
        if os.path.getsize(img_path) < 500 * 1024: 
            continue
            
        parent_dir = os.path.basename(os.path.dirname(img_path))
        
        match = metadata[metadata['image file path'].str.contains(parent_dir, na=False)]
        
        if not match.empty:
            row = match.iloc[0]
            print(f"Matched Image: {os.path.basename(img_path)} (Case: {row.get('patient_id')})")
            selected_img = img_path
            
            # Extract Info
            info['pathology'] = row.get('pathology', 'Unknown')
            info['type'] = row.get('abnormality type', 'Unknown')
            
            if 'ROI mask file path' in row:
                mask_csv_path = row['ROI mask file path']
                parts = mask_csv_path.split('/')
                for part in parts:
                    if '1.3.6.1.4' in part:
                        mask_candidates = glob.glob(os.path.join(root_dir, "**", part, "*.jpg"), recursive=True)
                        if not mask_candidates:
                             mask_candidates = glob.glob(os.path.join(root_dir, "**", part, "*.png"), recursive=True)
                             
                        if mask_candidates:
                            selected_mask = mask_candidates[0]
                            print(f"Found Mask: {selected_mask}")
                            break
            
            if selected_mask:
                return selected_img, selected_mask, info
    
    print("No Image-Mask pair found via CSV matching. Returning random large image.")
    for img_path in all_images:
        if os.path.getsize(img_path) > 1024 * 1024:
            return img_path, None, {}
            
    return all_images[0], None, {}

def predict_full_mammogram(image_path, yolo_model, resnet_model, gt_mask_path=None, info=None,
                           stride=256, yolo_conf=0.25, resnet_thresh=0.70):
    """
    Scans full mammogram with sliding window.
    Filters out background artifacts using breast segmentation.
    Displays Ground Truth if available and valid.
    Displays System Verdict and Ground Truth Info.
    """
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        return None

    original_img = cv2.imread(image_path)
    if original_img is None:
        return None
        
    vis_img = original_img.copy()
    h, w = original_img.shape[:2]
    
    print(f"Scanning image {w}x{h} with stride {stride}...")

    # --- 1. Breast Segmentation Filter ---
    gray = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    breast_mask = np.zeros_like(gray)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest_contour) > 5000:
            cv2.drawContours(breast_mask, [largest_contour], -1, 255, -1)
        else:
             breast_mask[:] = 255
    else:
        breast_mask[:] = 255

    # --- 2. Sliding Window ---
    resnet_boxes = []
    max_prob = 0.0
    
    for y in range(0, h, stride):
        for x in range(0, w, stride):
            # Check if this patch is inside the breast area
            cy, cx = y + PATCH_SIZE//2, x + PATCH_SIZE//2
            if cy < h and cx < w:
                if breast_mask[cy, cx] == 0:
                    continue # Skip patches outside breast

            patch = original_img[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
            if patch.shape[0] != PATCH_SIZE or patch.shape[1] != PATCH_SIZE:
                continue
            
            # --- YOLO ---
            results = yolo_model(patch, verbose=False, conf=yolo_conf)
            for r in results:
                if len(r.boxes) > 0:
                    for box in r.boxes:
                        bx1, by1, bx2, by2 = box.xyxy[0].cpu().numpy()
                        conf = box.conf[0].item()
                        # Convert to global
                        gx1, gy1, gx2, gy2 = int(x + bx1), int(y + by1), int(x + bx2), int(y + by2)
                        
                        # Draw YOLO (Green)
                        cv2.rectangle(vis_img, (gx1, gy1), (gx2, gy2), (0, 255, 0), 2)
                        cv2.putText(vis_img, f"YOLO {conf:.2f}", (gx1, gy1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            # --- ResNet ---
            patch_tensor = test_transforms(Image.fromarray(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(DEVICE)
            
            with torch.no_grad():
                out = resnet_model(patch_tensor)
                probs = torch.softmax(out, dim=1)
                p_malignant = probs[0][1].item()
                
                if p_malignant > max_prob:
                    max_prob = p_malignant

            if p_malignant > resnet_thresh:
                resnet_boxes.append((x, y, x+PATCH_SIZE, y+PATCH_SIZE, p_malignant))

    # --- 3. Draw ResNet Boxes ---
    for (x1, y1, x2, y2, conf) in resnet_boxes:
        color = (0, 255, 255) # Yellow
        label = f"Malignant {conf:.2f}"
        if conf > 0.95: 
            color = (0, 0, 255) # Red
            label = f"HIGH CONF {conf:.2f}"
            
        cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(vis_img, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
    # --- GROUND TRUTH OVERLAY ---
    if gt_mask_path and os.path.exists(gt_mask_path):
        try:
            print(f"Loading Provided Ground Truth Mask: {gt_mask_path}")
            gt_mask = cv2.imread(gt_mask_path, cv2.IMREAD_GRAYSCALE)
            if gt_mask is not None:
                mh, mw = gt_mask.shape[:2]
                ih, iw = vis_img.shape[:2]
                size_diff = abs(mh - ih) / ih + abs(mw - iw) / iw
                
                if size_diff > 0.2:
                    print(f"NOTE: GT Mask is significantly smaller ({mw}x{mh}) than the full image ({iw}x{ih}).")
                    print("      Skipping overlay because we lack coordinates to place it correctly.")
                else:
                    if gt_mask.shape != vis_img.shape[:2]:
                         gt_mask = cv2.resize(gt_mask, (iw, ih), interpolation=cv2.INTER_NEAREST)
                    
                    contours, _ = cv2.findContours(gt_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(vis_img, contours, -1, (255, 0, 0), 2) # Blue
                    cv2.putText(vis_img, "GROUND TRUTH (Blue)", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        except Exception as e:
            print(f"Error loading GT Mask: {e}")
            
    # --- LEGEND & VERDICT ---
    # Draw a filled white rectangle for legend background
    # Make it taller to fit Verdict
    cv2.rectangle(vis_img, (20, 70), (450, 400), (255, 255, 255), -1)
    cv2.rectangle(vis_img, (20, 70), (450, 400), (0, 0, 0), 2)
    
    y_off = 100
    cv2.putText(vis_img, "LEGEND:", (30, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    y_off += 30
    
    # Red
    cv2.rectangle(vis_img, (30, y_off-15), (50, y_off+5), (0, 0, 255), -1)
    cv2.putText(vis_img, "High Conf (>0.95)", (60, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    y_off += 30
    
    # Yellow
    cv2.rectangle(vis_img, (30, y_off-15), (50, y_off+5), (0, 255, 255), -1)
    cv2.putText(vis_img, f"Suspicious (>{resnet_thresh})", (60, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    y_off += 30
    
    # Green
    cv2.rectangle(vis_img, (30, y_off-15), (50, y_off+5), (0, 255, 0), -1)
    cv2.putText(vis_img, f"YOLO (>{yolo_conf})", (60, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    y_off += 30
    
    # Blue
    if gt_mask_path and os.path.exists(gt_mask_path):
        cv2.rectangle(vis_img, (30, y_off-15), (50, y_off+5), (255, 0, 0), 2) # Outline
        cv2.putText(vis_img, "Ground Truth", (60, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    else:
         cv2.putText(vis_img, "No GT Overlay", (30, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 50, 50), 1)
    y_off += 40

    # --- VERDICT ---
    cv2.putText(vis_img, "SYSTEM VERDICT:", (30, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    y_off += 30
    
    if max_prob > resnet_thresh:
        verdict = f"MALIGNANT (P={max_prob:.2f})"
        color = (0, 0, 255)
    else:
        verdict = f"BENIGN (Max P={max_prob:.2f})"
        color = (0, 200, 0)
    cv2.putText(vis_img, verdict, (30, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    y_off += 40

    # --- TRUTH ---
    if info:
        cv2.putText(vis_img, "TRUE PATHOLOGY:", (30, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        y_off += 30
        pathology = info.get('pathology', 'Unknown')
        ab_type = info.get('type', 'Unknown')
        truth_text = f"{ab_type} - {pathology}"
        cv2.putText(vis_img, truth_text, (30, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    else:
        cv2.putText(vis_img, "TRUE PATHOLOGY: Unknown", (30, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 100), 1)

    return vis_img

def main():
    print("=== Hybrid Detection System (YOLO + ResNet) ===")
    
    yolo, resnet = load_models(project_root)
    
    img_path, gt_mask_path, info = find_random_mammogram_with_gt(project_root)
    
    if not img_path:
        print("No images found.")
        return

    print(f"Predicting on: {img_path}")
    if gt_mask_path:
        print(f"With Ground Truth Mask: {gt_mask_path}")
    if info:
        print(f"Case Info: {info}")

    res_img = predict_full_mammogram(img_path, yolo, resnet, gt_mask_path=gt_mask_path, info=info)
    
    if res_img is not None:
        save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prediction_result.jpg")
        cv2.imwrite(save_path, res_img)
        print(f"Saved result to: {save_path}")

if __name__ == "__main__":
    main()
