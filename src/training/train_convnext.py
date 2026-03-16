import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np

import sys
# Add project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.models.convnext_classifier import ConvNeXtClassifier
from src.utils.config import PROCESSED_DATA_DIR, BATCH_SIZE, RANDOM_SEED

# Clean Dataset Path (Pre-resized 512x512)
CLEAN_DATA_DIR = os.path.join(PROCESSED_DATA_DIR, 'clean_full_dataset_512')

def train_convnext(epochs=35, lr=5e-5):  # ConvNeXt often trains well with slightly lower LR
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. Transforms
    # ConvNeXt uses standard ImageNet normalization
    # Resizing is not strictly needed as data is 512x512, but we ensure transforms are robust.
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
    
    # 2. Datasets
    train_dir = os.path.join(CLEAN_DATA_DIR, 'train')
    val_dir = os.path.join(CLEAN_DATA_DIR, 'test') 
    
    if not os.path.exists(train_dir):
        print(f"Error: Train directory not found: {train_dir}")
        return

    train_ds = datasets.ImageFolder(root=train_dir, transform=train_transform)
    val_ds = datasets.ImageFolder(root=val_dir, transform=val_transform)
    
    class_names = train_ds.classes
    print(f"Classes: {class_names}") 
    
    # 3. Loaders
    BATCH_SIZE_CLS = 16 # ConvNeXt might take a bit more VRAM than ResNet50
    num_workers = 4 

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE_CLS, shuffle=True, 
        num_workers=num_workers, pin_memory=True, persistent_workers=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE_CLS, shuffle=False, 
        num_workers=num_workers, pin_memory=True, persistent_workers=True
    )
    
    # 4. Model
    model = ConvNeXtClassifier(num_classes=len(class_names)).to(device)
    
    # 5. Optimization
    targets = train_ds.targets
    class_counts = np.bincount(targets)
    total_samples = len(targets)
    weights = total_samples / (len(class_names) * class_counts)
    class_weights = torch.FloatTensor(weights).to(device)
    print(f"Class Weights: {class_weights}")
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05) # ConvNeXt prefers higher weight decay
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=4)
    
    # Mixed Precision
    scaler = torch.amp.GradScaler('cuda')
    
    # 6. Training Loop
    best_acc = 0.0
    history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        
        for images, labels in loop:
            images, labels = images.to(device), labels.to(device)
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
            torch.save(model.state_dict(), os.path.join(PROCESSED_DATA_DIR, 'classifier_convnext_best.pth'))
            print("Saved Best Model!")
            
    # Save Final and Plot
    torch.save(model.state_dict(), os.path.join(PROCESSED_DATA_DIR, 'classifier_convnext_final.pth'))
    
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history['val_acc'], label='Val Acc')
    plt.legend()
    save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs', 'training_convnext_curve.png')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    print(f"Saved training curve to {save_path}")

def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum, correct, total = 0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            with torch.amp.autocast('cuda'):
                outputs = model(images)
                loss = criterion(outputs, labels)
            loss_sum += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return loss_sum / len(loader), correct / total

if __name__ == "__main__":
    train_convnext()
