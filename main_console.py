import torch
import cv2
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.attention_unet import AttentionUNet
from src.models.classifier import MammogramClassifier
from src.data.datasets.ddsm import CBISDDSMDataset
from src.data.datasets.mias import MammogramDataset
from src.data.datasets.mias import MammogramDataset
from src.utils.config import IMG_SIZE, RAW_DATA_DIR, DDSM_RAW_DIR, DDSM_META_FILE, META_FILE_PATH, PROCESSED_DATA_DIR
from src.pipeline.predict_hybrid import HybridPredictor, visualize_result, load_all_metadata, evaluate_dataset as evaluate_hybrid_dataset

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ddsm_metadata = None # Global cache for metadata

def load_segmenter():
    segmenter = AttentionUNet(n_channels=1, n_classes=1).to(device)
    seg_path = os.path.join(PROCESSED_DATA_DIR, 'unet_final.pth') # Or unet_best
    if os.path.exists(seg_path):
        segmenter.load_state_dict(torch.load(seg_path, map_location=device))
        segmenter.eval()
        return segmenter
    return None

def load_classifier(model_type):
    classifier = MammogramClassifier(num_classes=3).to(device)
    path = ""
    
    if model_type == 'DDSM':
        # Try explicit backup first
        path = os.path.join(PROCESSED_DATA_DIR, 'classifier_ddsm_best.pth')
        if not os.path.exists(path):
            # Fallback if user didn't rename, but warn
            path = os.path.join(PROCESSED_DATA_DIR, 'classifier_best.pth')
            print(f"[WARN] 'classifier_ddsm_best.pth' not found. Using '{path}'. Make sure this is actually the DDSM model!")
    
    elif model_type == 'MIAS':
        # Current run is likely MIAS
        path = os.path.join(PROCESSED_DATA_DIR, 'classifier_best.pth')
        
    elif model_type == 'COMBINED':
        path = os.path.join(PROCESSED_DATA_DIR, 'classifier_combined_best.pth')
        
    elif model_type == 'CONVNEXT':
        path = os.path.join(PROCESSED_DATA_DIR, 'classifier_convnext_best.pth')
    
    if os.path.exists(path):
        print(f"Loading weights from: {path}")
        classifier.load_state_dict(torch.load(path, map_location=device))
        classifier.eval()
        return classifier
    else:
        print(f"[ERR] Model file not found: {path}")
        return None

def predict_single_image(image_path, segmenter, classifier):
    if not os.path.exists(image_path):
        print("File not found.")
        return

    img_raw = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img_raw is None:
        print("Invalid image.")
        return

    # Preprocess
    img_resized = cv2.resize(img_raw, IMG_SIZE)
    img_tensor = img_resized.astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(img_tensor).unsqueeze(0).unsqueeze(0).to(device)

    # Segment
    mask_tensor = torch.zeros_like(img_tensor)
    if segmenter:
        with torch.no_grad():
            output_mask = segmenter(img_tensor)
            mask_tensor = (torch.sigmoid(output_mask) > 0.5).float()

    # Classify
    clf_input = torch.cat([img_tensor, mask_tensor, img_tensor], dim=1)
    
    classes = ['Normal', 'Benign', 'Malignant']
    with torch.no_grad():
        logits = classifier(clf_input)
        probs = torch.softmax(logits, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()

    print(f"\n>>> Prediction: {classes[pred_idx]} ({probs[0][pred_idx]:.2f})")
    print(f"    Normal: {probs[0][0]:.2f}, Benign: {probs[0][1]:.2f}, Malignant: {probs[0][2]:.2f}")

def run_hybrid_prediction(image_path, predictor):
    if not os.path.exists(image_path):
        print("File not found.")
        return

    print("Running Hybrid Analysis (YOLO + ResNet512 + Grad-CAM)...")
    try:
        result = predictor.predict(image_path)
        if not result:
            print("Prediction failed.")
            return

        # Print Report
        print("\n=== HYBRID ANALYSIS REPORT ===")
        print(f"Final Malignancy Score: {result['final_malignancy']:.2f}")
        print(f"Classification Probs: Norm {result['full_probs']['normal']:.2f} | Ben {result['full_probs']['benign']:.2f} | Mal {result['full_probs']['malignant']:.2f}")
        
        if result['detections']:
            print(f"YOLO Detections: {len(result['detections'])}")
            for i, det in enumerate(result['detections']):
                print(f"  Box {i+1}: Conf {det['yolo_conf']:.2f}, Crop Malignancy {det['crop_malignancy']:.2f}")
        else:
            print("YOLO Detections: None (Clean Image?)")
            
        # --- Ground Truth Lookup (Lazy Load) ---
        global ddsm_metadata
        gt_mask = None
        
        # Check if file is likely DDSM
        # 1. By filename pattern (e.g. from yolo dataset)
        # 2. By searching "image file path" in metadata if it's a raw file? 
        #    (But user drags local path, so we need to match basename or UID?)
        
        try:
            basename = os.path.basename(image_path)
            
            # Case A: User drags "ddsm_123.jpg" (YOLO processed file)
            if basename.startswith("ddsm_") and basename.endswith(".jpg"):
                if ddsm_metadata is None:
                    print("Loading Full DDSM Metadata for GT Lookup...")
                    ddsm_metadata = load_all_metadata()
                    
                idx_str = basename.split("_")[1].split(".")[0]
                # Wait, ddsm_X.jpg indices are from Mass Train ONLY in prepare_yolo!
                # If we use full metadata, index will mismatch.
                # SO: Check if we can map back to original UID or rely on Mass Train if it matches pattern.
                
                # Heuristic: If pattern matches, try Mass Train first?
                # Actually, our `prepare_yolo` script was only run on Mass Train. 
                # So if the file is `ddsm_X.jpg`, it IS from Mass Train.
                # But `load_all_metadata` returns concatenated DF.
                
                # To be safe: We should lookup properly. But we don't have a map from `ddsm_X` to UID globally accessible 
                # unless we re-run the random seed logic.
                pass # Skip complex reverse engineering for now, rely on `predict_hybrid` test logic if needed.
                
            # Case B: User drags a standard DDSM file (e.g., from "jpeg" folder directly)
            # Folder usually: .../1.3.6.1.4.1.9590.../1.3.6.../000000.dcm (or .jpg converted)
            # We can try to match the "image file path" suffix in metadata.
            
            # Let's try flexible search:
            if ddsm_metadata is None:
                 print("Loading Full DDSM Metadata for GT Lookup...")
                 ddsm_metadata = load_all_metadata()
                 
            # Search by partial path match (slow but effective for single image)
            # Metadata 'image file path' e.g.: Mass-Training_P_00001_LEFT_CC/1.3.6...
            # Local path might be: C:\...\jpeg\1.3.6...\000000.jpg
            
            # Extract UID: The folder name containing the image is usually the UID in DDSM structure
            # .../jpeg/UID/image.jpg
            parent_dir = os.path.basename(os.path.dirname(image_path))
            
            # Find row where 'image file path' contains this UID
            # Filter matches
            matches = ddsm_metadata[ddsm_metadata['image file path'].str.contains(parent_dir, na=False)]
            
            if not matches.empty:
                row = matches.iloc[0]
                print(f"Match found in DDSM: {row['patient_id']} ({row['pathology']})")
                
                mask_path_raw = row['ROI mask file path']
                mask_uid = mask_path_raw.strip().split('/')[2]
                jpeg_root = os.path.join(DDSM_RAW_DIR, 'jpeg')
                mask_dir = os.path.join(jpeg_root, mask_uid)
                
                if os.path.exists(mask_dir):
                     # Find first jpg
                     subfiles = [f for f in os.listdir(mask_dir) if f.lower().endswith('.jpg')]
                     if subfiles:
                         gt_mask = cv2.imread(os.path.join(mask_dir, subfiles[0]), cv2.IMREAD_GRAYSCALE)
                         print("Ground Truth Mask Loaded.")
            
        except Exception as e:
            print(f"GT Lookup Warning: {e}")

        save_path = "hybrid_console_result.png"
        visualize_result(result, save_path=save_path, gt_mask=gt_mask)
        
        # Open image automatically (Windows)
        if os.name == 'nt':
            os.startfile(save_path)
            
    except Exception as e:
        print(f"Error during hybrid prediction: {e}")

def evaluate_dataset(classifier, dataset_name, normal_only=False):
    print(f"\n--- Evaluating Loaded Model on {dataset_name} Dataset ---")
    
    dataset = None
    if dataset_name == 'MIAS':
        # Check if files exist
        if not os.path.exists(os.path.join(RAW_DATA_DIR, 'miasdb1.21')):
             print("MIAS data not found.")
             return
        dataset = MammogramDataset(metadata_file=META_FILE_PATH, root_dir=os.path.join(RAW_DATA_DIR, 'miasdb1.21'), transform=None)
    
    elif dataset_name == 'DDSM':
         dataset = CBISDDSMDataset(metadata_file=DDSM_META_FILE, root_dir=DDSM_RAW_DIR, transform=None)
         
    elif dataset_name == 'HYBRID':
         # Special handling for hybrid pipeline which doesn't use standard DataLoader in this script
         # It handles its own iteration over test set.
         # classifier here is actually the predictor object
         from src.pipeline.predict_hybrid import evaluate_dataset as evaluate_hybrid_dataset
         evaluate_hybrid_dataset(classifier, normal_only=normal_only)
         return

    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0) # 0 workers for safety in interactive mode
    
    all_preds = []
    all_labels = []
    
    print(f"Processing {len(dataset)} samples...")
    with torch.no_grad():
        for i, batch in enumerate(loader):
            images, masks, labels = batch
            inputs = torch.cat([images, masks, images], dim=1).to(device)
            labels = labels.to(device)
            
            outputs = classifier(inputs)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            if i % 10 == 0:
                print(f"Batch {i}/{len(loader)}...", end='\r')

    print("\nDone.")
    classes = ['Normal', 'Benign', 'Malignant']
    print(classification_report(all_labels, all_preds, labels=[0, 1, 2], target_names=classes, zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(all_labels, all_preds, labels=[0, 1, 2]))

def main():
    segmenter = load_segmenter()
    if segmenter:
        print("[System] Segmenter loaded for preprocessing.")
    
    active_classifier = None
    active_model_name = "None"

    while True:
        print(f"\n=== MAIN MENU (Active Model: {active_model_name}) ===")
        print("1. Select/Load Model")
        if active_classifier or active_model_name.startswith("HYBRID"):
            print("2. Predict Single Image")
            print("3. Evaluate on MIAS Dataset" + (" (N/A for Hybrid)" if active_model_name.startswith("HYBRID") else ""))
            print("4. Evaluate on DDSM Dataset (Standard Loop)")
        print("5. [New] Evaluate Patch Classifier (metrics)")
        print("6. [New] Evaluate YOLOv8 (mAP/Recall)")
        print("7. [New] Evaluate Full Classifier (metrics)")
        print("8. [New] Evaluate ConvNeXt Classifier (metrics)")
        print("x. Exit")
        
        choice = input("Select: ")
        
        if choice == '1':
            print("\nWhich model do you want to load?")
            print("1. DDSM Model (Standard ResNet)")
            print("2. MIAS Model (Standard ResNet)")
            print("3. Combined Model (Standard ResNet)")
            print("4. HYBRID Pipeline (YOLO + ResNet512 + Grad-CAM + GT)")
            print("5. HYBRID (Sick Only) Pipeline (Benign vs Malignant)")
            print("6. HYBRID (Meta-Classifier Fusion)")
            print("7. ConvNeXt Baseline Model (DDSM)")
            m_choice = input("Choice: ")
            
            if m_choice == '1':
                active_classifier = load_classifier('DDSM')
                active_model_name = "DDSM"
            elif m_choice == '2':
                active_classifier = load_classifier('MIAS')
                active_model_name = "MIAS"
            elif m_choice == '3':
                active_classifier = load_classifier('COMBINED')
                active_model_name = "COMBINED"
            elif m_choice == '4':
                # Lazy Load Hybrid Predictor
                if 'hybrid_predictor' not in locals() or hybrid_predictor is None:
                     print("Initializing Hybrid Predictor...")
                     hybrid_predictor = HybridPredictor()
                
                active_classifier = None # It's not a standard classifier
                active_model_name = "HYBRID"
                print("Hybrid Pipeline Activated.")
                
            elif m_choice == '5':
                # Lazy Load Hybrid Predictor (Sick Only)
                print("Initializing Hybrid Predictor (Sick Only)...")
                hybrid_predictor = HybridPredictor(model_type='sick_only')
                
                active_classifier = None
                active_model_name = "HYBRID_SICK"
                print("Hybrid (Sick Only) Pipeline Activated.")
                
            elif m_choice == '6':
                print("Initializing Hybrid Predictor (Meta-Classifier)...")
                hybrid_predictor = HybridPredictor(use_meta=True)
                
                active_classifier = None
                active_model_name = "HYBRID_META"
                print("Hybrid (Meta-Classifier) Pipeline Activated.")
                
            elif m_choice == '7':
                from src.models.convnext_classifier import ConvNeXtClassifier
                print("Initializing ConvNeXt Model...")
                classifier = ConvNeXtClassifier(num_classes=3).to(device)
                path = os.path.join(PROCESSED_DATA_DIR, 'classifier_convnext_best.pth')
                if os.path.exists(path):
                    classifier.load_state_dict(torch.load(path, map_location=device))
                    classifier.eval()
                    active_classifier = classifier
                    active_model_name = "CONVNEXT"
                    print(f"Loaded ConvNeXt weights from: {path}")
                else:
                    print(f"[ERR] Model file not found: {path}")
        
        elif choice == '2':
            if active_model_name.startswith("HYBRID"):
                path = input("Image Path (drag & drop): ").strip().strip('"')
                run_hybrid_prediction(path, hybrid_predictor)
            elif active_classifier:
                path = input("Image Path (drag & drop): ").strip().strip('"')
                predict_single_image(path, segmenter, active_classifier)
            else:
                print("Please load a model first.")
            
        elif choice == '3' and active_classifier:
            evaluate_dataset(active_classifier, 'MIAS')
            
        elif choice == '4':
            if active_model_name.startswith("HYBRID"):
                eval_type = input("Evaluate [1] Full DDSM (Malignant+Normal) or [2] Normal Only? [default 1]: ").strip()
                if eval_type == '2':
                    evaluate_dataset(hybrid_predictor, 'HYBRID', normal_only=True)
                else:
                    evaluate_dataset(hybrid_predictor, 'HYBRID', normal_only=False)
            elif active_classifier:
                evaluate_dataset(active_classifier, 'DDSM')
        
        elif choice == '5':
            from src.training.evaluate_classifier_patches import evaluate_classifier as eval_patches
            print("Running Patch Classifier Evaluation...")
            try:
                eval_patches()
            except Exception as e:
                print(f"Error evaluating patches: {e}")

        elif choice == '6':
            from src.training.evaluate_yolo_metrics import evaluate_yolo_metrics
            print("Running YOLOv8 Evaluation...")
            try:
                evaluate_yolo_metrics()
            except Exception as e:
                 print(f"Error evaluating YOLO: {e}")

        elif choice == '7':
             from src.training.evaluate_classifier import evaluate_classifier as eval_full
             print("Running Full Classifier Evaluation...")
             try:
                 eval_full()
             except Exception as e:
                 print(f"Error evaluating full classifier: {e}")

        elif choice == '8':
             from src.training.evaluate_convnext import evaluate_convnext as eval_convnext
             print("Running ConvNeXt Evaluation on DDSM...")
             try:
                 eval_convnext()
             except Exception as e:
                 print(f"Error evaluating ConvNeXt classifier: {e}")

        elif choice == 'x':
            break

if __name__ == "__main__":
    main()
