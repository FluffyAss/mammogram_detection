import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve, confusion_matrix, classification_report
import pandas as pd

# Add project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.pipeline.predict_hybrid import HybridPredictor, load_all_metadata, DDSM_RAW_DIR
from tqdm import tqdm

def evaluate_and_tune_threshold():
    print("Initializing HybridPredictor with Meta-Classifier...")
    predictor = HybridPredictor(model_type='clean', use_meta=True)
    
    if predictor.meta_model is None:
        print("Error: Meta-Model not loaded. Cannot perform threshold tuning.")
        return

    print("\n--- Starting Full DDSM Evaluation for Threshold Tuning ---")
    
    # 1. Load Metadata (Test Sets only, as in evaluate_dataset)
    from src.utils.config import DDSM_META_FILE
    csv_dir = os.path.dirname(DDSM_META_FILE)
    test_files = [
        'mass_case_description_test_set.csv',
        'calc_case_description_test_set.csv'
    ]
    
    dfs_test = []
    for f in test_files:
        path = os.path.join(csv_dir, f)
        if os.path.exists(path):
            try:
                dfs_test.append(pd.read_csv(path))
            except: pass
            
    if not dfs_test:
        print("Error: No Test Set metadata found.")
        return
        
    df_test = pd.concat(dfs_test, ignore_index=True)
    print(f"Test Set Size: {len(df_test)} samples.")
    
    # 2. Iterate and Collect Probabilities
    y_true = []
    y_prob = []  # Store raw probabilities instead of binary predictions
    failed_paths = [] # Keep track for Error Analysis later
    
    processed_count = 0
    skipped_count = 0
    
    jpeg_root = os.path.join(DDSM_RAW_DIR, 'jpeg')
    
    for idx, row in tqdm(df_test.iterrows(), total=len(df_test), desc="Collecting Probabilities"):
        try:
            # Resolve Image Path
            img_path_raw = row['image file path']
            img_uid = img_path_raw.strip().split('/')[2]
            img_dir = os.path.join(jpeg_root, img_uid)
            
            if not os.path.exists(img_dir):
                skipped_count += 1
                continue
                
            subfiles = [f for f in os.listdir(img_dir) if f.lower().endswith('.jpg')]
            if not subfiles:
                skipped_count += 1
                continue
                
            best_img = max([os.path.join(img_dir, f) for f in subfiles], key=os.path.getsize)
            
            # Determine GT Label
            pathology = row['pathology']
            label = 1 if 'MALIGNANT' in pathology else 0
            
            # Predict
            res = predictor.predict(best_img, verbose=False)
            if res is None:
                skipped_count += 1
                continue
                
            y_true.append(label)
            y_prob.append(res['final_malignancy']) # Store the raw score
            
            if label == 1 and res['final_malignancy'] <= 0.5:
                # Add to failed paths if it's a False Negative at default 0.5 threshold
                failed_paths.append((best_img, label, res['final_malignancy']))

            processed_count += 1
            
        except Exception as e:
            skipped_count += 1
            continue

    print(f"\nProcessed: {processed_count}, Skipped/Missing: {skipped_count}")
    
    if not y_true:
        print("No valid predictions made.")
        return

    y_true = np.array(y_true)
    y_prob = np.array(y_prob)

    # Save failed paths for Error Analysis task
    failed_df = pd.DataFrame(failed_paths, columns=['image_path', 'true_label', 'predicted_prob'])
    failed_df.to_csv('false_negatives.csv', index=False)
    print(f"Saved {len(failed_df)} False Negative paths to 'false_negatives.csv' for later Error Analysis.")

    # 3. Analyze Thresholds
    print("\n--- Threshold Analysis ---")
    
    # ROC Curve
    fpr, tpr, thresholds_roc = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    
    # Precision-Recall Curve (Better for imbalanced, though test set is decently balanced here)
    precision, recall, thresholds_prc = precision_recall_curve(y_true, y_prob)
    
    # Calculate F1 score for each threshold
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10) # Avoid div zero
    best_f1_idx = np.argmax(f1_scores)
    best_threshold = thresholds_prc[best_f1_idx] if best_f1_idx < len(thresholds_prc) else 0.5
    
    print(f"ROC AUC: {roc_auc:.4f}")
    print(f"Best Threshold (by F1-Score): {best_threshold:.4f}")
    
    # Let's test a few specific thresholds manually to show the trade-off
    test_thresholds = [0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]
    print("\nTrade-off table across different thresholds:")
    print(f"{'Threshold':<10} | {'Recall (Mal)':<15} | {'Precision (Mal)':<15} | {'Accuracy':<10} | {'False Positives':<15} | {'False Negatives':<15}")
    print("-" * 90)
    
    for thresh in test_thresholds:
        y_pred = (y_prob > thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        acc = (tp + tn) / (tp + tn + fp + fn)
        rec = tp / (tp + fn) if (tp+fn) > 0 else 0
        prec = tp / (tp + fp) if (tp+fp) > 0 else 0
        
        # Highlight current 0.5 threshold
        marker = " (Current)" if thresh == 0.5 else ""
        print(f"{thresh:<10.3f}{marker} | {rec:<15.3f} | {prec:<15.3f} | {acc:<10.3f} | {fp:<15} | {fn:<15}")

    # Plotting
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate (Recall)')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    
    plt.subplot(1, 2, 2)
    plt.plot(recall, precision, color='blue', lw=2, label='PR curve')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    
    plt.tight_layout()
    plot_path = "threshold_tuning_curves.png"
    plt.savefig(plot_path)
    print(f"\nSaved ROC and PR curves to {plot_path}")

if __name__ == "__main__":
    evaluate_and_tune_threshold()
