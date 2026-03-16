import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler, random_split
from torchvision import datasets, transforms, models
import os
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import sys

# Add project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.utils.config import PROCESSED_DATA_DIR, RANDOM_SEED, BATCH_SIZE

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.1):
        super(FocalLoss, self).__init__()
        self.alpha = alpha # Тензор весов классов [N]
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        import torch.nn.functional as F
        # Вычисляем CrossEntropy без редукции с Label Smoothing
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha, label_smoothing=self.label_smoothing)
        
        # Получаем вероятности истинных классов для вычисления (1 - pt)
        # pt = exp(-CE) - для label smoothing это аппроксимация, но работает отлично на практике
        pt = torch.exp(-ce_loss)
        
        # Считаем Focal Loss
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()
def train_crop_classifier(epochs=50, lr=1e-4):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    crops_root = os.path.join(PROCESSED_DATA_DIR, 'crops_dataset')
    if not os.path.exists(crops_root):
        print("Error: Crops dataset not found. Run prepare_crops.py first.")
        return

    # 1. Advanced Transforms for Maximum Robustness
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(45),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=10),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.1),
        transforms.RandomGrayscale(p=0.1),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.2),
        transforms.ToTensor(),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.1)), # Simulated occlusion / calcification noise
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 2. Datasets
    train_dir = os.path.join(crops_root, 'train')
    test_dir = os.path.join(crops_root, 'test')
    
    if not os.path.exists(train_dir) or not os.path.exists(test_dir):
        print("Error: train/test split folders not found. Re-run prepare_crops.py with the Patient-Aware split.")
        return
        
    train_dataset = datasets.ImageFolder(root=train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(root=test_dir, transform=val_transform)
    
    classes = train_dataset.classes
    print(f"Classes: {classes}") # Should be ['BENIGN', 'MALIGNANT', 'NORMAL']
    print(f"Train Size: {len(train_dataset)} | Val Size: {len(val_dataset)}")

    # 3. Handle Imbalance (Weighted Sampler)
    # Count classes in train_dataset
    targets = train_dataset.targets
    class_counts = np.bincount(targets)
    print(f"Train Class Counts: {class_counts}")
    
    class_weights = 1. / class_counts
    sample_weights = [class_weights[t] for t in targets]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))

    # 4. DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=32, sampler=sampler, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

    # 5. Model (DenseNet121)
    model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
    # Modify last layer
    num_ftrs = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(num_ftrs, len(classes))
    )
    model = model.to(device)

    # 6. Optimization
    # Create Focal Loss alpha weights inversely proportional to class frequencies to handle severe imbalance
    alpha_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
    alpha_weights = alpha_weights / alpha_weights.sum() # Normalize to sum=1
    print(f"Focal Loss Alpha Weights: {alpha_weights}")
    
    criterion = FocalLoss(alpha=alpha_weights, gamma=2.0, label_smoothing=0.1)
    # AdamW with weight decay for better generalization
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    # Cosine Annealing with Warm Restarts
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=2, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler()

    # 7. Training Loop
    best_acc = 0.0
    best_loss = float('inf')
    epochs_no_improve = 0
    patience = 10 # Early stopping patience
    history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for images, labels in loop:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            running_loss += loss.item()
            loop.set_postfix(loss=loss.item())
            
        epoch_loss = running_loss / len(train_loader)
        history['train_loss'].append(epoch_loss)
        
        # Validation
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
        val_loss /= len(val_loader)
        val_acc = correct / total
        
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Step the Cosine scheduler
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | LR: {current_lr:.2e}")
        
        # Save based on Accuracy
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(PROCESSED_DATA_DIR, 'crop_classifier_densenet_best.pth'))
            print("Saved Best Model (Accuracy)!")
            
        # Early Stopping logic based on Val Loss
        if val_loss < best_loss:
            best_loss = val_loss
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            print(f"EarlyStopping counter: {epochs_no_improve} out of {patience}")
            
        if epochs_no_improve >= patience:
            print("\nEarly Stopping Triggered! Validation loss hasn't improved.")
            break

    # Plot
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.legend()
    plt.title('Loss')
    
    plt.subplot(1, 2, 2)
    plt.plot(history['val_acc'], label='Val Accuracy')
    plt.legend()
    plt.title('Accuracy')
    
    plt.savefig('crop_training_curve.png')
    print("Training Complete. Curve saved.")

if __name__ == "__main__":
    train_crop_classifier()
