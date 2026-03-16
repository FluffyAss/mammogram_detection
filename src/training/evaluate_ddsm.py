import torch
from torch.utils.data import DataLoader
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.data.datasets.ddsm import CBISDDSMDataset
from src.models.classifier import MammogramClassifier
from src.utils.config import DDSM_RAW_DIR, DDSM_META_FILE, PROCESSED_DATA_DIR, BATCH_SIZE

def evaluate_ddsm_reverse():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print("=== Reverse Cross-Dataset Evaluation (MIAS Model -> DDSM Data) ===")

    # 1. Load Dataset (Directly instantiate DDSM dataset)
    print("Loading DDSM dataset...")
    # Using transform=None ensures basic resizing/norm is applied by the dataset class
    dataset = CBISDDSMDataset(metadata_file=DDSM_META_FILE, root_dir=DDSM_RAW_DIR, transform=None)
    
    # We want to test on the whole DDSM or a subset? 
    # Let's test on the whole DDSM to see how the small model handles big data.
    # Or to be fair, we should use the Validation set of DDSM?
    # Actually, since the model barely saw DDSM (if at all, assuming we are doing this experiment cleanly),
    # testing on the entire DDSM dataset is a valid "Generalization to new population" test.
    
    print(f"Total DDSM samples: {len(dataset)}")
    
    # Use config batch size (which is 16 for classifier usually, or 4 if not updated, let's use 16 for speed if valid)
    eval_batch_size = 16 
    loader = DataLoader(dataset, batch_size=eval_batch_size, shuffle=False, num_workers=4)

    # 2. Load Model (Which should be the MIAS-trained one now)
    print("Loading model (Expectation: MIAS-trained weights)...")
    model = MammogramClassifier(num_classes=3).to(device)
    
    # We load the currently active 'best' model (which comes from the recent training run)
    model_path = os.path.join(PROCESSED_DATA_DIR, 'classifier_best.pth')
    
    if not os.path.exists(model_path):
        model_path = os.path.join(PROCESSED_DATA_DIR, 'classifier_final.pth')
        
    if not os.path.exists(model_path):
        print("Error: No trained model found.")
        return

    model.load_state_dict(torch.load(model_path, map_location=device))
    print(f"Model loaded from {model_path}")
    
    model.eval()

    # 3. Evaluate
    all_preds = []
    all_labels = []
    
    print("Running inference on DDSM...")
    with torch.no_grad():
        for batch in loader:
            images, masks, labels = batch
            
            # Prepare input: Cat(Image, Mask, Image)
            inputs = torch.cat([images, masks, images], dim=1)
            
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 4. Metrics
    all_labels_np = np.array(all_labels)
    all_preds_np = np.array(all_preds)
    
    # Classes: 0=Normal, 1=Benign, 2=Malignant
    classes = ['Normal', 'Benign', 'Malignant']
    
    # Force 3x3 matrix
    cm = confusion_matrix(all_labels_np, all_preds_np, labels=[0, 1, 2])
    
    print("\nClassification Report (DDSM Data):")
    print(classification_report(all_labels_np, all_preds_np, labels=[0, 1, 2], target_names=classes, zero_division=0))

    # Plot
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted (MIAS Model)')
    plt.ylabel('True (DDSM Data)')
    plt.title('Reverse Cross-Dataset: MIAS Model on DDSM Data')
    plt.savefig('ddsm_reverse_evaluation_matrix.png')
    print("Confusion matrix saved to ddsm_reverse_evaluation_matrix.png")

if __name__ == "__main__":
    evaluate_ddsm_reverse()
