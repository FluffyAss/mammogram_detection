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

from src.data.datasets.mias import MammogramDataset
from src.models.classifier import MammogramClassifier
from src.utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR, BATCH_SIZE

def evaluate_mias():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. Define Paths (Hardcoded as per user request/environment)
    # MIAS images are in data/raw/miasdb1.21
    # Info.txt is in data/raw/Info.txt
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_dir = os.path.join(project_root, 'data')
    raw_dir = os.path.join(data_dir, 'raw')
    
    mias_root = os.path.join(raw_dir, 'miasdb1.21')
    info_path = os.path.join(raw_dir, 'Info.txt')
    
    print(f"Loading MIAS dataset from: {mias_root}")
    print(f"Using metadata: {info_path}")
    
    # 2. Load Dataset
    # transform=None because dataset class handles resizing/norm internally
    dataset = MammogramDataset(metadata_file=info_path, root_dir=mias_root, transform=None)
    
    print(f"Total samples: {len(dataset)}")
    
    # Use higher batch size for eval
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=4)

    # 3. Load Model (DDSM Trained)
    print("Loading DDSM-trained model...")
    model = MammogramClassifier(num_classes=3).to(device)
    
    model_path = os.path.join(PROCESSED_DATA_DIR, 'classifier_best.pth')
    if not os.path.exists(model_path):
        model_path = os.path.join(PROCESSED_DATA_DIR, 'classifier_final.pth')
        
    if not os.path.exists(model_path):
        print("Error: No trained model found (classifier_best.pth or classifier_final.pth).")
        return

    model.load_state_dict(torch.load(model_path, map_location=device))
    print(f"Model loaded from {model_path}")
    
    model.eval()

    # 4. Evaluate
    all_preds = []
    all_labels = []
    
    print("Running inference...")
    with torch.no_grad():
        for batch in loader:
            images, masks, labels = batch
            
            # Prepare input: Cat(Image, Mask, Image) to match DDSM training format
            # MIAS dataset returns (1, 512, 512) for image and mask
            inputs = torch.cat([images, masks, images], dim=1)
            
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 5. Metrics
    all_labels_np = np.array(all_labels)
    all_preds_np = np.array(all_preds)
    
    # Classes: 0=Normal, 1=Benign, 2=Malignant
    classes = ['Normal', 'Benign', 'Malignant']
    
    # Force 3x3 matrix
    cm = confusion_matrix(all_labels_np, all_preds_np, labels=[0, 1, 2])
    
    print("\n=== Cross-Dataset Evaluation (MIAS) ===")
    print(classification_report(all_labels_np, all_preds_np, labels=[0, 1, 2], target_names=classes, zero_division=0))

    # Plot
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted')
    plt.ylabel('True (MIAS)')
    plt.title('Cross-Dataset Confusion Matrix (Training: DDSM -> Test: MIAS)')
    plt.savefig('mias_evaluation_matrix.png')
    print("Confusion matrix saved to mias_evaluation_matrix.png")

if __name__ == "__main__":
    evaluate_mias()
