import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import os
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np

# Add project root
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.models.classifier import MammogramClassifier
from src.utils.config import PROCESSED_DATA_DIR, BATCH_SIZE, RANDOM_SEED

# Clean Dataset Path (Pre-resized 512x512)
CLEAN_DATA_DIR = os.path.join(PROCESSED_DATA_DIR, 'clean_full_dataset_512')

def get_sick_only_indices(dataset, target_classes_indices):
    """
    Returns indices of samples that belong to the target classes (e.g., Benign, Malignant).
    Excludes the unwanted class (e.g., Normal).
    """
    indices = []
    print(f"Scanning dataset for allowed classes: {target_classes_indices}...")
    for i in range(len(dataset)):
        # ImageFolder targets are integers
        if dataset.targets[i] in target_classes_indices:
            indices.append(i)
    return indices

def train_sick_only(epochs=30, lr=1e-4):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. Transforms (Same as Clean)
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 2. Load Full Dataset
    train_dir = os.path.join(CLEAN_DATA_DIR, 'train')
    val_dir = os.path.join(CLEAN_DATA_DIR, 'test') 
    
    if not os.path.exists(train_dir):
        print(f"Error: Train directory not found: {train_dir}")
        return

    full_train_ds = datasets.ImageFolder(root=train_dir, transform=train_transform)
    full_val_ds = datasets.ImageFolder(root=val_dir, transform=val_transform)
    
    # Identify Classes
    # Expected: ['benign', 'malignant', 'normal']
    # Indices: 0, 1, 2 (usually alphabetical)
    print(f"Classes found: {full_train_ds.class_to_idx}")
    
    try:
        idx_benign = full_train_ds.class_to_idx['benign']
        idx_malignant = full_train_ds.class_to_idx['malignant']
        # idx_normal = full_train_ds.class_to_idx['normal']
    except KeyError as e:
        print(f"Error: Missing class folder {e}")
        return

    allowed_indices = [idx_benign, idx_malignant]
    print(f"Keeping only indices: {allowed_indices} (Benign, Malignant)")
    
    # 3. Filter Dataset (Subset)
    train_indices = get_sick_only_indices(full_train_ds, allowed_indices)
    val_indices = get_sick_only_indices(full_val_ds, allowed_indices)
    
    train_ds = Subset(full_train_ds, train_indices)
    val_ds = Subset(full_val_ds, val_indices)
    
    print(f"Train Set: {len(train_ds)} sick samples (from {len(full_train_ds)})")
    print(f"Val Set: {len(val_ds)} sick samples (from {len(full_val_ds)})")
    
    # 4. Loaders
    BATCH_SIZE_CLS = 16 # Reduced from 32 to 16 for OOM
    num_workers = 4 

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE_CLS, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE_CLS, shuffle=False, num_workers=num_workers, pin_memory=True)
    
    # 5. Model (BINARY: 2 Classes)
    # Important: The model will output 2 logits. 
    # Logic: 0 -> Benign, 1 -> Malignant? 
    # Note: ImageFolder maps 'benign'->0, 'malignant'->1 if 'normal' is absent?
    # NO. Subset keeps original targets!
    # So 'benign' is still 0, 'malignant' is still 1. 
    # As long as 'benign' comes before 'malignant' alphabetically, they are 0 and 1.
    # 'normal' is 2. Since we exclude 2, we only see 0 and 1.
    # So `num_classes=2` is correct, and outputs will map to indices 0 and 1.
    
    model = MammogramClassifier(num_classes=2).to(device)
    
    # 6. Optimization
    # Recalculate weights for just 2 classes?
    # Or just use balanced (1.0 each) if close?
    # Benign vs Malignant count is roughly 356 vs 276 in test.
    # Training is likely similar imbalance. 
    # Let's count quickly from indices logic? No, expensive.
    # Let's use simple class weights based on approximate ratio if needed, or 1.0.
    # Benign is usually majority class in DDSM masses.
    # Let's calculate weights dynamically for robustness.
    
    # Extract labels from Subset (slow, iterate)
    # y_train = [full_train_ds.targets[i] for i in train_indices]
    # counts = np.bincount(y_train)
    # But np.bincount(y_train) will have size 3 (0, 1, 0 for normal).
    # counts = counts[:2]
    # weights = len(y_train) / (2 * counts)
    
    # Easier: Just use 1.0 for now, Focal Loss handles hard cases better, but we use CE.
    # Default CE is fine for slight imbalance.
    class_weights = None 
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)
    scaler = torch.amp.GradScaler('cuda')
    
    # 7. Training Loop
    best_acc = 0.0
    history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        
        for images, labels in loop:
            images = images.to(device)
            labels = labels.to(device)
            
            # Label Correction?
            # If ImageFolder assigned 0->Benign, 1->Malignant, 2->Normal.
            # We only have 0 and 1. So labels are correct for 2-class model.
            
            optimizer.zero_grad()
            
            with torch.amp.autocast('cuda'):
                outputs = model(images)
                loss = criterion(outputs, labels)
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            running_loss += loss.item()
            loop.set_postfix(loss=loss.item())
            
        avg_train_loss = running_loss / len(train_loader)
        history['train_loss'].append(avg_train_loss)
        
        # Validation
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        scheduler.step(val_loss)
        
        print(f"Epoch {epoch+1}: Train Loss {avg_train_loss:.4f} | Val Loss {val_loss:.4f} | Val Acc {val_acc:.4f}")
        
        if val_acc > best_acc:
            best_acc = val_acc
            save_path = os.path.join(PROCESSED_DATA_DIR, 'classifier_sick_only_best.pth')
            torch.save(model.state_dict(), save_path)
            print("Saved Best SICK-ONLY Model!")
            
    # Plot
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history['val_acc'], label='Val Acc')
    plt.legend()
    plt.savefig('training_sick_only_curve.png')

def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            loss_sum += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
    return loss_sum / len(loader), correct / total

if __name__ == "__main__":
    train_sick_only()
