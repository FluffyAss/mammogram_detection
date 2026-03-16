import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Subset
import os
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.data.datasets.combined import get_combined_dataset
from src.models.classifier import MammogramClassifier
from src.utils.config import PROCESSED_DATA_DIR, BATCH_SIZE, RANDOM_SEED
import albumentations as A

def train_combined(epochs=30, lr=1e-4):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. Dataset
    # Define transforms (simple ones for now, mainly resizing is handled by dataset)
    # Ideally should use albumentations here if dataset supports it. 
    # Our datasets accept 'transform', let's use a basic one.
    transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=20, p=0.5),
        # A.RandomBrightnessContrast(p=0.2), # Be careful with medical images
    ])
    
    dataset = get_combined_dataset(transform=None) # Start simple without heavy aug first
    if dataset is None: return

    # Split
    # Since ConcatDataset doesn't have .samples attribute easily accessible for patient-aware split across both,
    # we will use Random Split for this experiment (acceptable for "Fusion" proof of concept).
    # Ideally: merge metadata dfs and do patient split.
    
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    
    generator = torch.Generator().manual_seed(RANDOM_SEED)
    train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=generator)
    
    print(f"Train size: {len(train_ds)}, Val size: {len(val_ds)}")
    
    # Loaders - Use Config BATCH_SIZE (usually 16 for classifier)
    # If config BATCH_SIZE is 4 (from Segmenter), we might want 16 here.
    # Let's verify and force 16 if it's too small.
    actual_batch_size = 16 if BATCH_SIZE < 8 else BATCH_SIZE
    
    train_loader = DataLoader(train_ds, batch_size=actual_batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=actual_batch_size, shuffle=False, num_workers=4, pin_memory=True)
    
    # 2. Model
    print("Initializing Combined Classifier...")
    model = MammogramClassifier(num_classes=3).to(device)
    
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # 3. Train Loop
    best_acc = 0.0
    
    train_losses = []
    val_losses = []
    val_accuracies = []

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=True)
        
        for batch in loop:
            images, masks, labels = batch
            
            # Input: (Img, Mask, Img) -> 3 channels
            inputs = torch.cat([images, masks, images], dim=1).to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            loop.set_postfix(loss=loss.item())
            
        avg_train_loss = running_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        
        # Validation
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                images, masks, labels = batch
                inputs = torch.cat([images, masks, images], dim=1).to(device)
                labels = labels.to(device)
                
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        avg_val_loss = val_loss / len(val_loader)
        val_acc = correct / total
        
        val_losses.append(avg_val_loss)
        val_accuracies.append(val_acc)
        
        print(f"Epoch {epoch+1}: Train Loss={avg_train_loss:.4f}, Val Loss={avg_val_loss:.4f}, Val Acc={val_acc:.4f}")
        
        # Save Best
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(PROCESSED_DATA_DIR, 'classifier_combined_best.pth'))
            print("Saved Best Model (Combined)")

    # Save Final
    torch.save(model.state_dict(), os.path.join(PROCESSED_DATA_DIR, 'classifier_combined_final.pth'))
    
    # Plot
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train')
    plt.plot(val_losses, label='Val')
    plt.title('Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(val_accuracies, label='Accuracy')
    plt.title('Accuracy')
    plt.legend()
    
    plt.savefig('combined_training_curves.png')
    print("Done. Saved curves.")

if __name__ == "__main__":
    train_combined()
