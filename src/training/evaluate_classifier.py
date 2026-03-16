import torch
from torch.utils.data import DataLoader, Subset
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

from src.data.factory import get_dataset
from src.models.classifier import MammogramClassifier
from src.models.convnext_classifier import ConvNeXtClassifier
from src.utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR, BATCH_SIZE, RANDOM_SEED
import albumentations as A

def evaluate_classifier(model_type='resnet'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. Load Dataset & Split (Same logic as training to ensure we evaluate on VAL set)
    print("Loading dataset...")
    dataset = get_dataset(transform=None)
    
    val_percent = 0.2
    
    # Patient-aware split (GROUP K-FOLD style split)
    if hasattr(dataset, 'samples'):
        # Extract Patient IDs from samples
        patient_ids = []
        for s in dataset.samples:
            if hasattr(dataset, 'meta_df'):
                 row = dataset.meta_df.iloc[s['row_id']]
                 patient_ids.append(row['patient_id']) # DDSM has patient_id column
            else:
                 patient_ids.append(s['row_id'])

        unique_patients = sorted(list(set(patient_ids)))
        n_val_patients = int(len(unique_patients) * val_percent)
        
        # Shuffle patients
        np.random.seed(RANDOM_SEED)
        val_patients = set(np.random.choice(unique_patients, n_val_patients, replace=False))
        
        # Validation indices
        val_indices = [i for i, pid in enumerate(patient_ids) if pid in val_patients]
        
        print(f"Patient-aware split: {len(val_indices)} val samples for evaluation.")
    else:
        # Fallback
        print("Warning: Performing random split (potential data leakage).")
        # Re-generate same random indices
        generator = torch.Generator().manual_seed(RANDOM_SEED)
        indices = torch.randperm(len(dataset), generator=generator).tolist()
        val_len = int(len(dataset) * val_percent)
        val_indices = indices[:val_len]

    # Create Subset and Loader
    val_ds = Subset(dataset, val_indices)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    # 2. Load Model
    print(f"Loading {model_type} model...")
    if model_type == 'convnext':
        model = ConvNeXtClassifier(num_classes=3).to(device)
        best_model_path = os.path.join(PROCESSED_DATA_DIR, 'classifier_convnext_best.pth')
        final_model_path = os.path.join(PROCESSED_DATA_DIR, 'classifier_convnext_final.pth')
    else:
        model = MammogramClassifier(num_classes=3).to(device)
        # Prefer best model, fallback to final
        best_model_path = os.path.join(PROCESSED_DATA_DIR, 'classifier_best.pth')
        final_model_path = os.path.join(PROCESSED_DATA_DIR, 'classifier_final.pth')
    
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path, map_location=device))
        print(f"Loaded BEST model: {best_model_path}")
    elif os.path.exists(final_model_path):
        model.load_state_dict(torch.load(final_model_path, map_location=device))
        print(f"Loaded FINAL model: {final_model_path}")
    else:
        print("Error: No trained model found.")
        return

    model.eval()

    # 3. Evaluate
    all_preds = []
    all_labels = []
    
    print("Evaluating...")
    with torch.no_grad():
        for images, masks, labels in val_loader:
            if model_type == 'convnext':
                # ConvNeXt was trained using ImageFolder which loads standard RGB images (3 identical channels)
                # It did not use the explicit mask in the middle channel.
                inputs = images.expand(-1, 3, -1, -1)
            else:
                # Prepare input for ResNet (3 channels: Img + Mask + Img)
                inputs = torch.cat([images, masks, images], dim=1)
                
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 4. Metrics & Plotting
    # Force 3 classes (0, 1, 2) to ensure matrix is always 3x3 even if 'Normal' (0) is missing from data
    all_labels_np = np.array(all_labels)
    all_preds_np = np.array(all_preds)
    
    classes = ['Normal', 'Benign', 'Malignant']
    cm = confusion_matrix(all_labels_np, all_preds_np, labels=[0, 1, 2])
    
    print("\nClassification Report:")
    # Use labels=[0,1,2] to include all potential classes in report, or dynamic
    print(classification_report(all_labels_np, all_preds_np, labels=[0, 1, 2], target_names=classes, zero_division=0))

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.savefig('confusion_matrix.png')
    print("Confusion matrix saved to confusion_matrix.png")

if __name__ == "__main__":
    evaluate_classifier()
