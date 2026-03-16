import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

import sys
# Add project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.models.convnext_classifier import ConvNeXtClassifier
from src.utils.config import PROCESSED_DATA_DIR

# Clean Dataset Path (Pre-resized 512x512)
CLEAN_DATA_DIR = os.path.join(PROCESSED_DATA_DIR, 'clean_full_dataset_512')

def evaluate_convnext():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_dir = os.path.join(CLEAN_DATA_DIR, 'test') 
    
    if not os.path.exists(val_dir):
        print(f"Error: Test directory not found: {val_dir}")
        return

    val_ds = datasets.ImageFolder(root=val_dir, transform=val_transform)
    class_names = val_ds.classes
    print(f"Evaluating on {len(val_ds)} images with classes: {class_names}") 
    
    val_loader = DataLoader(
        val_ds, batch_size=16, shuffle=False, 
        num_workers=4, pin_memory=True
    )
    
    print("Loading ConvNeXt model...")
    model = ConvNeXtClassifier(num_classes=len(class_names)).to(device)
    best_model_path = os.path.join(PROCESSED_DATA_DIR, 'classifier_convnext_best.pth')
    
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path, map_location=device))
        print(f"Loaded BEST model: {best_model_path}")
    else:
        print("Error: No trained ConvNeXt model found.")
        return

    model.eval()

    all_preds = []
    all_labels = []
    
    print("Evaluating...")
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            with torch.amp.autocast('cuda'):
                outputs = model(images)
                
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_labels_np = np.array(all_labels)
    all_preds_np = np.array(all_preds)
    
    cm = confusion_matrix(all_labels_np, all_preds_np)
    
    print("\nClassification Report (DDSM Test Set):")
    print(classification_report(all_labels_np, all_preds_np, target_names=class_names, zero_division=0))

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('ConvNeXt Confusion Matrix (DDSM)')
    plt.savefig('confusion_matrix_convnext.png')
    print("Confusion matrix saved to confusion_matrix_convnext.png")

if __name__ == "__main__":
    evaluate_convnext()
