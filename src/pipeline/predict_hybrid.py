import torch
import torch.nn as nn
from torchvision import models, transforms
import cv2
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
from ultralytics import YOLO

try:
    import xgboost as xgb
except ImportError:
    xgb = None

# Add project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pandas as pd
from src.utils.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, DDSM_RAW_DIR, DDSM_META_FILE
from src.models.classifier import MammogramClassifier
from src.utils.cleaning import clean_breast_mask 

class CropClassifier(nn.Module):
    def __init__(self, num_classes=2):
        super(CropClassifier, self).__init__()
        self.model = models.densenet121(weights=None) # Load structure only
        num_ftrs = self.model.classifier.in_features
        self.model.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_ftrs, num_classes)
        )
        
    def forward(self, x):
        return self.model(x)

class HybridPredictor:
    def __init__(self, model_type='clean', use_meta=False):
        """
        model_type: 'clean' (3-class), 'sick_only' (2-class), or 'old' (fallback)
        use_meta: whether to use XGBoost Meta-Classifier for final fusion
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_type = model_type
        self.use_meta = use_meta
        print(f"Hybrid Predictor using device: {self.device} | Mode: {self.model_type} | Meta: {self.use_meta}")
        
        # 1. Load XGBoost Meta-Model (if enabled)
        self.meta_model = None
        if self.use_meta:
            if xgb is None:
                print("Warning: xgboost not installed. Falling back to formula fusion.")
                self.use_meta = False
            else:
                meta_path = os.path.join(PROCESSED_DATA_DIR, 'meta_classifier.json')
                if os.path.exists(meta_path):
                    self.meta_model = xgb.XGBClassifier()
                    self.meta_model.load_model(meta_path)
                    print(f"Loaded Meta-Classifier from {meta_path}")
                else:
                    print(f"Warning: Meta-Model not found at {meta_path}. Falling back to formula.")
                    self.use_meta = False

        # 2. Load YOLO
        yolo_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                                 'training', 'runs', 'detect', 'ddsm_yolo_run', 'weights', 'best.pt')
        if not os.path.exists(yolo_path):
            yolo_path = 'yolov8n.pt' 
        self.yolo = YOLO(yolo_path)
        
        # 2. Load Full Classifier
        self.clean_model_loaded = False
        self.sick_only_loaded = False
        
        if model_type == 'sick_only':
            num_classes = 2 # Benign, Malignant
            model_path = os.path.join(PROCESSED_DATA_DIR, 'classifier_sick_only_best.pth')
            self.full_classifier = MammogramClassifier(num_classes=num_classes).to(self.device)
            
            if os.path.exists(model_path):
                print(f"\n[HybridPredictor] Loading SICK-ONLY Full Classifier from {model_path}")
                state_dict = torch.load(model_path, map_location=self.device)
                self.full_classifier.load_state_dict(state_dict)
                self.sick_only_loaded = True
            else:
                print(f"Warning: Sick-only model not found at {model_path}")
                
        else:
            # Default Clean (3-class) or Old
            num_classes = 3
            self.full_classifier = MammogramClassifier(num_classes=num_classes).to(self.device)
            
            clean_model_path = os.path.join(PROCESSED_DATA_DIR, 'classifier_clean_best.pth')
            old_model_path = os.path.join(PROCESSED_DATA_DIR, 'classifier_best.pth')
            
            if os.path.exists(clean_model_path):
                print(f"\n[HybridPredictor] Loading CLEAN/RETRAINED Full Classifier from {clean_model_path}")
                state_dict = torch.load(clean_model_path, map_location=self.device)
                self.full_classifier.load_state_dict(state_dict)
                self.clean_model_loaded = True
            elif os.path.exists(old_model_path):
                 print(f"\n[HybridPredictor] Loading OLD Full Classifier from {old_model_path}")
                 state_dict = torch.load(old_model_path, map_location=self.device)
                 self.full_classifier.load_state_dict(state_dict)

        self.full_classifier.eval()
        
        # --- Grad-CAM Hooks ---
        self.gradients = None
        self.activations = None
        
        def save_activation(module, input, output):
            self.activations = output
            
        def save_gradient(module, grad_input, grad_output):
            self.gradients = grad_output[0]
            
        target_layer = self.full_classifier.model.layer4
        target_layer.register_forward_hook(save_activation)
        target_layer.register_full_backward_hook(save_gradient)
        
        # 3. Load Crop Classifier
        self.crop_classifier = CropClassifier(num_classes=3).to(self.device)
        crop_model_path = os.path.join(PROCESSED_DATA_DIR, 'crop_classifier_densenet_best.pth')
        if os.path.exists(crop_model_path):
             print(f"Loading Crop Classifier from {crop_model_path}...")
             state_dict = torch.load(crop_model_path, map_location=self.device)
             self.crop_classifier.model.load_state_dict(state_dict)
        self.crop_classifier.eval()
        
        self.transform_common = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Dedicated Transform for DenseNet Local Patches (Trained on 224x224)
        self.transform_crop = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def generate_heatmap(self, input_tensor, target_class_idx):
        """Generates Grad-CAM heatmap for the target class."""
        self.full_classifier.zero_grad()
        output = self.full_classifier(input_tensor)
        
        # Check boundary
        if target_class_idx >= output.shape[1]:
            target_class_idx = output.shape[1] - 1
            
        score = output[0, target_class_idx]
        score.backward()
        
        gradients = self.gradients
        activations = self.activations
        
        weights = torch.mean(gradients, dim=(2, 3))[0]
        
        cam = torch.zeros(activations.shape[2:], dtype=torch.float32, device=self.device)
        for i, w in enumerate(weights):
            cam += w * activations[0, i, :, :]
            
        cam = torch.relu(cam)
        cam = cam - torch.min(cam)
        cam = cam / (torch.max(cam) + 1e-7)
        
        return cam.cpu().detach().numpy() 

    def predict(self, image_path, verbose=True):
        # Read Image
        img_bgr = cv2.imread(image_path)
        if img_bgr is None: return None
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]
        
        # Pad if the image is smaller than the DenseNet PATCH_SIZE
        PATCH_SIZE = 512
        if h < PATCH_SIZE or w < PATCH_SIZE:
            pad_h = max(0, PATCH_SIZE - h)
            pad_w = max(0, PATCH_SIZE - w)
            img_bgr = cv2.copyMakeBorder(img_bgr, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0,0,0))
            img_rgb = cv2.copyMakeBorder(img_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0,0,0))
            h, w = img_rgb.shape[:2]

        
        # --- A. Step 1: YOLO Detection ---
        results = self.yolo(img_rgb, verbose=False, conf=0.15) # YOLO handles its own verbose
        boxes = results[0].boxes.data.cpu().numpy() 
        
        # --- Apply Non-Maximum Suppression (NMS) to merge overlapping boxes ---
        if len(boxes) > 0:
            nms_boxes = []
            nms_scores = []
            for box in boxes:
                x1, y1, x2, y2, conf, cls = box
                nms_boxes.append([float(x1), float(y1), float(x2 - x1), float(y2 - y1)]) # xywh format for cv2.dnn.NMSBoxes
                nms_scores.append(float(conf))
                
            # Perform NMS: high score threshold (already handled by YOLO), but strict overlap (IoU) threshold
            iou_threshold = 0.1 # Very strict: if boxes overlap by more than 10%, keep only the highest confidence one
            indices = cv2.dnn.NMSBoxes(nms_boxes, nms_scores, score_threshold=0.15, nms_threshold=iou_threshold)
            
            if len(indices) > 0:
                filtered_boxes = boxes[indices.flatten()]
            else:
                filtered_boxes = []
        else:
            filtered_boxes = []
            
        detections = []
        # --- B. Step 2: DenseNet Sliding Window (Like predict_hybrid_dense.py) ---
        # 1. Quick breast mask
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        breast_mask = np.zeros_like(gray)
        if contours:
             cv2.drawContours(breast_mask, [max(contours, key=cv2.contourArea)], -1, 255, -1)
        else:
             breast_mask[:] = 255

        PATCH_SIZE = 512
        stride = 256 # Faster for evaluation than 128
        
        y_steps = range(0, h - PATCH_SIZE + 1, stride)
        if not y_steps and h >= PATCH_SIZE: y_steps = [0]
        x_steps = range(0, w - PATCH_SIZE + 1, stride)
        if not x_steps and w >= PATCH_SIZE: x_steps = [0]
        
        global_max_mal = 0.0
        global_max_ben = 0.0
        global_max_norm = 0.0
        global_mean_norm = []
        global_mean_mal = []
        
        patches_batch = []
        
        for y in y_steps:
            for x in x_steps:
                cy, cx = y + PATCH_SIZE//2, x + PATCH_SIZE//2
                if cy < h and cx < w and breast_mask[cy, cx] == 0:
                    continue 
                    
                patch = img_rgb[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
                if patch.shape[0] != PATCH_SIZE or patch.shape[1] != PATCH_SIZE:
                     continue
                     
                patch_tensor = self.transform_crop(patch) # Output is [3, 224, 224] CPU tensor
                patches_batch.append(patch_tensor)
                
        # --- Batch Inference for DenseNet (Massive Speedup) ---
        if patches_batch:
            BATCH_SIZE = 64 # Fits easily in VRAM for 224x224 crops
            with torch.no_grad():
                for i in range(0, len(patches_batch), BATCH_SIZE):
                    batch = torch.stack(patches_batch[i:i+BATCH_SIZE]).to(self.device)
                    # Safe batched inference
                    c_out = self.crop_classifier(batch)
                    
                    c_probs = torch.softmax(c_out, dim=1).cpu().numpy() # [BatchSize, 3]
                    
                    for probs in c_probs:
                        mal_prob = float(probs[1])
                        ben_prob = float(probs[0])
                        norm_prob = float(probs[2])
                        
                        if mal_prob > global_max_mal: global_max_mal = mal_prob
                        if ben_prob > global_max_ben: global_max_ben = ben_prob
                        if norm_prob > global_max_norm: global_max_norm = norm_prob
                        global_mean_norm.append(norm_prob)
                        global_mean_mal.append(mal_prob)

        l_max_mal = global_max_mal
        l_max_ben = global_max_ben
        l_max_norm = global_max_norm
        l_mean_norm = float(np.mean(global_mean_norm)) if global_mean_norm else 0.0
        l_mean_mal = float(np.mean(global_mean_mal)) if global_mean_mal else 0.0
        
        # We still collect YOLO boxes for drawing/features
        for box in filtered_boxes:
            x1, y1, x2, y2, conf, cls = box
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
            
            # Use max global as placeholder since we scanned the whole image anyway
            detections.append({
                'box': [x1, y1, x2, y2],
                'yolo_conf': float(conf),
                'crop_malignancy': l_max_mal,
                'crop_benign_prob': l_max_ben, 
                'crop_normal_prob': l_mean_norm,
                'area_ratio': ((x2-x1) * (y2-y1)) / (w * h) 
            })

        # --- C. Step 3: Full Classifier ---
        if self.clean_model_loaded or self.sick_only_loaded:
            if verbose: print(f"[HybridPredictor] Using New Logic ({self.model_type}).")
            # NEW LOGIC: Preprocess -> Resize -> Inference
            # 1. Clean Artifacts
            cleaned_img = clean_breast_mask(img_bgr)
            if cleaned_img is None: 
                if verbose: print("[HybridPredictor] Cleaning FAILED (Fallback to raw)")
                cleaned_img = img_bgr # Fallback
            else:
                if verbose: print(f"[HybridPredictor] Cleaning SUCCESS. Shape: {cleaned_img.shape}")
            
            cleaned_rgb = cv2.cvtColor(cleaned_img, cv2.COLOR_BGR2RGB)
            
            # 2. Transform (Resize, Norm)
            full_input = self.transform_common(cleaned_rgb).unsqueeze(0).to(self.device)
            # TTA: Horizontal Flip
            flipped_rgb = cv2.flip(cleaned_rgb, 1)
            flipped_input = self.transform_common(flipped_rgb).unsqueeze(0).to(self.device)
            
            # 3. Inference with TTA
            with torch.no_grad():
                out_orig = self.full_classifier(full_input)
                out_flip = self.full_classifier(flipped_input)
                
                probs_orig = torch.softmax(out_orig, dim=1)
                probs_flip = torch.softmax(out_flip, dim=1)
                
                # Average probabilities (TTA Smoothing)
                full_probs = (probs_orig + probs_flip) / 2.0
                
                if self.sick_only_loaded:
                    full_norm_prob = 0.0
                    full_ben_prob = full_probs[0][0].item()
                    full_mal_prob = full_probs[0][1].item()
                else:
                    full_ben_prob = full_probs[0][0].item()
                    full_mal_prob = full_probs[0][1].item()
                    full_norm_prob = full_probs[0][2].item()
                
            target_class_idx = 1 # Malignant index is 1 for both cases (Benign=0, Malignant=1, Normal=2)
            
        else:
            # OLD LOGIC: Gray + Mask + Gray
            img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
            img_gray_resized = cv2.resize(img_gray, (224, 224))
            img_gray_tensor = torch.from_numpy(img_gray_resized).float().unsqueeze(0) / 255.0 
            
            mask_resized = np.zeros((224, 224), dtype=np.float32) # Not used anymore but kept to avoid shape errors
            mask_tensor = torch.from_numpy(mask_resized).unsqueeze(0)
            
            full_input = torch.cat([img_gray_tensor, mask_tensor, img_gray_tensor], dim=0).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                full_out = self.full_classifier(full_input)
                full_probs_t = torch.softmax(full_out, dim=1) # [Normal, Benign, Malignant]
                
                full_norm_prob = full_probs_t[0][0].item()
                full_ben_prob = full_probs_t[0][1].item()
                full_mal_prob = full_probs_t[0][2].item()
                
            target_class_idx = 2 # Malignant index

        # --- D. Fusion Logic ---
        heatmap = None
        
        # Gather features for Meta-Classifier
        y_boxes = len(filtered_boxes)
        y_max_conf = max([float(b[4]) for b in filtered_boxes]) if len(filtered_boxes) > 0 else 0.0
        max_bbox_area = max([d['area_ratio'] for d in detections]) if detections else 0.0
        
        if self.use_meta and self.meta_model is not None:
            # Current Features: 11 
            # g_norm, g_ben, g_mal, y_boxes, y_max_conf, l_max_mal, l_mean_mal, max_bbox_area, l_max_ben, l_max_norm, l_mean_norm
            features = np.array([[full_norm_prob, full_ben_prob, full_mal_prob, 
                                  y_boxes, y_max_conf, l_max_mal, l_mean_mal,
                                  max_bbox_area, l_max_ben, l_max_norm, l_mean_norm]])
            
            # Predict Probability of Class 1 (Malignant)
            meta_probs = self.meta_model.predict_proba(features)[0]
            final_mal_score = float(meta_probs[1])
            if verbose: print(f"[HybridPredictor] Meta-Classifier Score: {final_mal_score:.3f}")
            
            # Override: If DenseNet is EXTREMELY mathematically confident about a YOLO box, trust it over the ensemble
            if l_max_mal > 0.85:
                final_mal_score = max(final_mal_score, l_max_mal * 0.9)
                
        else:
            # Fallback Formula
            if l_max_mal > 0.0:
                final_mal_score = max(full_mal_prob, l_max_mal)
            else:
                final_mal_score = full_mal_prob 
                
        # --- Grad-CAM Trigger ---
        if full_mal_prob > 0.3 or final_mal_score > 0.50: 
             if verbose: print(f"Triggering Grad-CAM...")
             with torch.enable_grad():
                 full_input.requires_grad = True
                 heatmap = self.generate_heatmap(full_input, target_class_idx=target_class_idx)

        return {
            'detections': detections,
            'full_probs': {'normal': full_norm_prob, 'benign': full_ben_prob, 'malignant': full_mal_prob},
            'final_malignancy': final_mal_score,
            'full_mal_prob': full_mal_prob,
            'l_max_mal': l_max_mal,
            'l_max_ben': l_max_ben,
            'l_max_norm': l_max_norm,
            'l_mean_norm': l_mean_norm,
            'l_mean_mal': l_mean_mal,
            'image': img_rgb,
            'heatmap': heatmap
        }

def load_all_metadata():
    """
    Loads and concatenates all 4 DDSM CSV files (Mass/Calc Train/Test).
    Returns a single DataFrame.
    """
    csv_dir = os.path.dirname(DDSM_META_FILE)
    dfs = []
    
    files = [
        'mass_case_description_train_set.csv',
        'mass_case_description_test_set.csv',
        'calc_case_description_train_set.csv',
        'calc_case_description_test_set.csv'
    ]
    
    for f in files:
        path = os.path.join(csv_dir, f)
        if os.path.exists(path):
            try:
                df = pd.read_csv(path)
                dfs.append(df)
            except Exception as e:
                print(f"Error loading {f}: {e}")
                
    if dfs:
        full_df = pd.concat(dfs, ignore_index=True)
        print(f"Loaded Consolidated Metadata: {len(full_df)} rows.")
        return full_df
    return pd.DataFrame()

def evaluate_dataset(predictor, limit=None, normal_only=False):
    """
    Evaluates the Hybrid Predictor on the full DDSM Test Set.
    """
    mode = getattr(predictor, 'model_type', 'unknown')
    print(f"\n--- Starting Full DDSM Evaluation (Hybrid Pipeline | Mode: {mode}) ---")
    
    # 1. Load Metadata
    if normal_only:
        print("\n[!] NORMAL_ONLY mode enabled. Skipping Benign/Malignant cases.")
        df_test = pd.DataFrame()
    else:
        df = load_all_metadata()
        if df.empty:
            print("Error: No metadata found.")
            return

    # 2. Filter for Test Sets only
    # DDSM files are usually split into ..._train_set.csv and ..._test_set.csv
    # We can't easily know which file a row came from in the concatenated DF unless we added a column.
    # But usually 'mass_case_description_test_set' rows are what we want.
    # Let's try to reload only test sets for evaluation to be strict?
    # Or just evaluate everything? No, train on train, eval on test.
    if not normal_only:
        import glob
        csv_dir = os.path.join(DDSM_RAW_DIR, 'csv') # Assuming standard location
        if not os.path.exists(csv_dir):
             print(f"Error: csv dir not found at {csv_dir}")
             return
        
        dfs_test = []
        for f in glob.glob(os.path.join(csv_dir, "*test_set*.csv")):
            try:
                dfs_test.append(pd.read_csv(f))
            except: pass
            
        if not dfs_test:
            print("Error: No Test Set metadata found.")
            return
            
        df_test = pd.concat(dfs_test, ignore_index=True)
        print(f"Test Set Size: {len(df_test)} samples.")
    else:
        df_test = pd.DataFrame()
    
    # 3. Iterate
    y_true = []
    y_pred_hybrid = []
    y_pred_global = []
    y_pred_local = []
    y_score_hybrid = []
    
    count_malignant = 0
    count_benign = 0
    processed_count = 0
    skipped_count = 0
    
    from tqdm import tqdm
    jpeg_root = os.path.join(DDSM_RAW_DIR, 'jpeg')
    
    for idx, row in tqdm(df_test.iterrows(), total=len(df_test), desc="Evaluating"):
        try:
            # Resolve Image Path
            img_path_raw = row['image file path']
            img_uid = img_path_raw.strip().split('/')[2]
            img_dir = os.path.join(jpeg_root, img_uid)
            
            # Find first jpg
            if not os.path.exists(img_dir):
                skipped_count += 1
                continue
                
            subfiles = [f for f in os.listdir(img_dir) if f.lower().endswith('.jpg')]
            if not subfiles:
                skipped_count += 1
                continue
                
            # Use largest file (usually the full mammogram, skipping crops)
            best_img = max([os.path.join(img_dir, f) for f in subfiles], key=os.path.getsize)
            
            # Determine GT Label: Benign -> 0, Malignant -> 1
            pathology = str(row['pathology']).upper()
            is_mal = 'MALIGNANT' in pathology
            label = 1 if is_mal else 0
            
            # Predict
            res = predictor.predict(best_img, verbose=False)
            if res is None:
                skipped_count += 1
                continue
                
            # Thresholding
            pred_score = res['final_malignancy']
            pred_hybrid_label = 1 if pred_score >= 0.50 else 0
            
            global_mal = res['full_mal_prob']
            pred_global_label = 1 if global_mal >= 0.50 else 0
            
            local_mal = res['l_max_mal']
            pred_local_label = 1 if local_mal >= 0.50 else 0
            
            y_true.append(label)
            y_pred_hybrid.append(pred_hybrid_label)
            y_pred_global.append(pred_global_label)
            y_pred_local.append(pred_local_label)
            y_score_hybrid.append(pred_score)
            
            if is_mal:
                count_malignant += 1
            else:
                count_benign += 1
                
            processed_count += 1
                
            if limit is not None and processed_count >= limit:
                break
                
        except Exception as e:
            print(f"Error on {idx}: {e}")
            skipped_count += 1
            continue
            
    print(f"\n--- Passed First Stage ---")
    print(f"Evaluated {count_malignant} Malignant cases and {count_benign} Benign cases.")

    # --- ADD NORMAL (HEALTHY) IMAGES TO EVALUATION ---
    print("\n--- Searching for NORMAL (Healthy) Images ---")
    
    # Evaluate as many healthy images as there are malignant tumors to preserve 1:1 ratio
    normal_count = 0
    
    normal_root = os.path.join(DDSM_RAW_DIR, 'normal_cases')
    if os.path.exists(normal_root):
         normal_files = glob.glob(os.path.join(normal_root, "*.jpg")) + glob.glob(os.path.join(normal_root, "*.png"))
         if normal_only:
             target_normals = len(normal_files) if limit is None else limit
         else:
             target_normals = min(count_malignant, len(normal_files))
             
         print(f"Found {len(normal_files)} potential NORMAL images. Evaluating up to {target_normals} images...")
         for img_file in tqdm(normal_files[:target_normals], desc="Evaluating NORMAL images"):
              try:
                  res = predictor.predict(img_file, verbose=False)
                  if res is None: continue
                  
                  pred_score = res['final_malignancy']
                  pred_hybrid_label = 1 if pred_score >= 0.50 else 0
                  pred_global_label = 1 if res['full_mal_prob'] >= 0.50 else 0
                  pred_local_label = 1 if res['l_max_mal'] >= 0.50 else 0
                  
                  y_true.append(0) # 0 = Non-Malignant
                  y_pred_hybrid.append(pred_hybrid_label)
                  y_pred_global.append(pred_global_label)
                  y_pred_local.append(pred_local_label)
                  y_score_hybrid.append(pred_score)
                  
                  normal_count += 1
                  processed_count += 1
                  
              except Exception as e:
                  print(f"Error evaluating normal {img_file}: {e}")
    else:
         print("\n[!] 'normal_cases' directory not found.")
         print("[!] The core CBIS-DDSM subset only contains tumors. Skipping NORMAL evaluation.")         
    print(f"Added {normal_count} strictly NORMAL (Healthy) images to evaluation.")

    print(f"\nTotal Processed: {processed_count}, Skipped: {skipped_count}")
    
    if y_true:
        from sklearn.metrics import classification_report, accuracy_score, balanced_accuracy_score, confusion_matrix
        
        print("\n" + "="*50)
        print("          DETAILED EVALUATION REPORT")
        print("="*50)
        
        def print_model_stats(name, y_true, y_pred):
            print(f"\n--- {name} ---")
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            total_cases = len(y_true)
            actual_pos = max(1, tp + fn)
            actual_neg = max(1, tn + fp)
            
            print(f"Всего снимков: {total_cases}")
            print(f"Найдено злокачественных: {tp} из {tp + fn} (Точность нахождения/Recall: {tp/actual_pos*100:.1f}%)")
            print(f"Отсеяно здоровых/доброкачественных: {tn} из {tn + fp} (Специфичность: {tn/actual_neg*100:.1f}%)")
            print(f"Ложные тревоги (Здоровые названы больными): {fp}")
            print(f"Пропущенные больные (Больные названы здоровыми): {fn}")
            
            print("\n", classification_report(y_true, y_pred, target_names=['Non-Malignant', 'Malignant'], zero_division=0))
            print(f"Общая точность (Accuracy): {accuracy_score(y_true, y_pred):.4f}")
            print(f"Сбалансированная точность: {balanced_accuracy_score(y_true, y_pred):.4f}")

        print_model_stats("1. GLOBAL CLASSIFIER (ResNet/ConvNeXt)", y_true, y_pred_global)
        print_model_stats("2. LOCAL CLASSIFIER (YOLO + DenseNet)", y_true, y_pred_local)
        print_model_stats("3. FINAL HYBRID DECISION (XGBoost)", y_true, y_pred_hybrid)
        print("="*50)
    else:
        print("No valid predictions made.")

def visualize_result(res, save_path="hybrid_result.png", gt_mask=None):
    img = res['image'].copy()
    h, w = img.shape[:2]
    
    # --- 1. Draw Ground Truth Mask (Contour in BLUE) ---
    if gt_mask is not None:
        # Ensure mask matches image size
        if gt_mask.shape[:2] != (h, w):
            gt_mask = cv2.resize(gt_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        
        # Binary threshold
        _, thresh = cv2.threshold(gt_mask, 127, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Draw dotted or thick blue line
        cv2.drawContours(img, contours, -1, (255, 0, 0), 3) # Blue
        cv2.putText(img, "Ground Truth", (10, h-50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    # 2. Draw Heatmap (if exists)
    if res.get('heatmap') is not None:
        heatmap = res['heatmap']
        
        # Resize with Cubic Interpolation for smoothness
        heatmap = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_CUBIC)
        
        # Smooth suppression of low values (instead of hard cut-off)
        heatmap = np.maximum(heatmap, 0)
        heatmap = heatmap ** 2 # Highlights peaks, suppresses noise
        
        # Normalize again after power
        if np.max(heatmap) > 0:
            heatmap = heatmap / np.max(heatmap)
            
        # Optional: Gaussian Blur to remove grid artifacts
        heatmap = cv2.GaussianBlur(heatmap, (15, 15), 0)
        
        # Colorize
        heatmap_uint8 = np.uint8(255 * heatmap)
        colored_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        
        # Blend based on heatmap intensity (Alpha Blending)
        # alpha = heatmap * 0.5 (max opacity 0.5)
        # dst = src * (1 - alpha) + overlay * alpha
        
        heatmap_3ch = np.dstack([heatmap]*3) # (H, W, 3)
        alpha = heatmap_3ch * 0.5 
        
        img_float = img.astype(np.float32)
        colored_float = colored_heatmap.astype(np.float32)
        
        blended = img_float * (1 - alpha) + colored_float * alpha
        img = blended.astype(np.uint8)
        
        cv2.putText(img, "Grad-CAM Activation", (10, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    
    # 2. Draw boxes
    for det in res['detections']:
        x1, y1, x2, y2 = det['box']
        yolo_conf = det['yolo_conf']
        crop_mal = det['crop_malignancy']
        
        color = (0, 0, 255) if crop_mal > 0.5 else (0, 255, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        
        label = f"Malignancy: {crop_mal:.2f} (YOLO: {yolo_conf:.2f})"
        cv2.putText(img, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
    # 3. Add Full Image Scores
    full_text = f"Global: Norm {res['full_probs']['normal']:.2f} | Ben {res['full_probs']['benign']:.2f} | Mal {res['full_probs']['malignant']:.2f}"
    final_text = f"FINAL DIAGNOSIS: {'MALIGNANT' if res['final_malignancy'] > 0.5 else 'BENIGN/NORMAL'} ({res['final_malignancy']:.2f})"
    
    cv2.putText(img, full_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(img, final_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255) if res['final_malignancy'] > 0.5 else (0, 255, 0), 3)
    
    # Convert RGB to BGR for saving
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(save_path, img_bgr)
    print(f"Saved visualization to {save_path}")

if __name__ == "__main__":
    predictor = HybridPredictor()
    
    # Test on random images from validation set
    yolo_val_dir = os.path.join(PROCESSED_DATA_DIR, 'yolo_dataset', 'images', 'val')
    
    if os.path.exists(yolo_val_dir):
        import random
    if os.path.exists(yolo_val_dir):
        import random
        # 1. Load Metadata for Ground Truth lookup (matching prepare_yolo.py logic)
        print(f"Loading FULL metadata...")
        df = load_all_metadata()
        if df.empty:
             print("Warning: Metadata empty.")
        
        # IMPORTANT: Shuffle with same seed 42 as in prepare_yolo.py
        # Wait, prepare_yolo ONLY used mass_train. If we use full DF, indices will mismatch unless we reproduce exact logic.
        # But wait, prepare_yolo ONLY PROCESSED mass_train!
        # If we trained YOLO on mass_train only, then test images are from mass_train (val split).
        # So we should stick to mass_train for consistency if we use INDEX lookup.
        # BUT if we want to support GENERAL lookup, we should match by UID?
        # The filename `ddsm_{idx}.jpg` depends on the index within the original processed DF.
        
        # Let's revert to loading mass_train for index lookup to be safe for `ddsm_X.jpg` files.
        # But if user drags a file from TEST set, it won't be ddsm_X.jpg, it will be original name or processed name?
        # If user drags raw file, filename is whatever.
        
        # Current logic relies on `ddsm_{idx}` which implies it came from our `prepare_yolo` script.
        # `prepare_yolo` ONLY processed `DDSM_META_FILE` (mass_train).
        # So for validation files, we MUST use mass_train DF.
        
        # However, for general `main_console` usage, we might get files from anywhere.
        # Let's keep `ddsm_X` logic tied to mass_train, but adding full DF support for future.
        
        df_train = pd.read_csv(DDSM_META_FILE)
        df_shuffled = df_train.sample(frac=1, random_state=42).reset_index(drop=True)
        
        jpeg_root = os.path.join(DDSM_RAW_DIR, 'jpeg')

        files = [f for f in os.listdir(yolo_val_dir) if f.endswith('.jpg')]
        if files:
            # Shuffle and iterate until we find a Grad-CAM case
            random.shuffle(files)
            found_gradcam = False
            
            print(f"Searching for a Grad-CAM case (YOLO Miss + High Full Confidence)...")
            
            for i, rand_file in enumerate(files[:50]): # Limit search to 50
                path = os.path.join(yolo_val_dir, rand_file)
                result = predictor.predict(path)
                
                if result:
                    # --- Ground Truth Lookup ---
                    gt_mask = None
                    try:
                        # Filename pattern: ddsm_123.jpg
                        if rand_file.startswith("ddsm_"):
                            idx_str = rand_file.split("_")[1].split(".")[0]
                            yolo_idx = int(idx_str)
                            
                            row = df_shuffled.iloc[yolo_idx]
                            mask_dir_raw = row['ROI mask file path'] # STUDY/SERIES/SOP
                            mask_uid = mask_dir_raw.strip().split('/')[2]
                            mask_dir = os.path.join(jpeg_root, mask_uid)
                            
                            # Heuristic to find binary mask if multiple images in folder
                            subfiles = [f for f in os.listdir(mask_dir) if f.lower().endswith('.jpg')]
                            if subfiles:
                                cand_path = os.path.join(mask_dir, subfiles[0])
                                if len(subfiles) > 1:
                                    # Choose one with fewer unique values (binary mask)
                                    best_f, best_val = cand_path, 256
                                    for sf in subfiles:
                                        tmp = cv2.imread(os.path.join(mask_dir, sf), cv2.IMREAD_GRAYSCALE)
                                        uv = len(np.unique(tmp)) if tmp is not None else 256
                                        if uv < best_val:
                                            best_val = uv
                                            best_f = os.path.join(mask_dir, sf)
                                    cand_path = best_f
                                
                                gt_mask = cv2.imread(cand_path, cv2.IMREAD_GRAYSCALE)
                                print(f"Loaded GT Mask from {cand_path}")
                    except Exception as e:
                        print(f"GT Lookup failed for {rand_file}: {e}")

                    # Check if Grad-CAM was generated
                    if result.get('heatmap') is not None:
                        print(f"\nFOUND GRAD-CAM CASE: {rand_file}")
                        print(f"Full Malignancy: {result['final_malignancy']:.2f}")
                        
                        save_path = f"hybrid_gt_test_{i}.png"
                        visualize_result(result, save_path=save_path, gt_mask=gt_mask)
                        found_gradcam = True
                        # break # Keep going for a few more examples? No, one is fine for now.
            
            if not found_gradcam:
                 print("\nNo Grad-CAM cases found in random sample of 50 images.")
                 print("Try running again or pick a specific known tough case.")
        else:
            print("No test images found.")
    else:
        print("Validation dir not found.")
