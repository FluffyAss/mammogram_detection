import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import copy
from tqdm import tqdm
import random
from torch.utils.data import Subset
import os

# Config
# Config
BATCH_SIZE = 16
NUM_EPOCHS = 5      # 5 epochs enough for head tuning
LEARNING_RATE = 1e-5

def train_classifier_patches():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data Directories
    data_dir = r"C:\Users\APIN\PycharmProjects\mag_mammogram_detection\data\processed\patches\classifier"
    
    # Transforms
    # Patches are already 512x512 and cropped/cleaned.
    # Just need tensor conversion and norm.
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'test': transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    # Datasets
    image_datasets = {x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x])
                      for x in ['train', 'test']}
    
    # --- 3. BALANCED UNDERSAMPLING FOR FINE-TUNING ---
    # We have ~77k Normal, ~3.7k Sick.
    # Training on 77k Normal makes epochs slow (20 min).
    # Solution: Train on ALL Sick + Equivalent subset of Normal.
    # Total ~7.4k images -> Epoch ~2 min.
    
    train_ds = image_datasets['train']
    targets = train_ds.targets # List of class indices
    class_to_idx = train_ds.class_to_idx
    
    idx_normal = [i for i, t in enumerate(targets) if t == class_to_idx['normal']]
    idx_benign = [i for i, t in enumerate(targets) if t == class_to_idx['benign']]
    idx_malignant = [i for i, t in enumerate(targets) if t == class_to_idx['malignant']]
    
    # Number of sick samples
    n_sick = len(idx_benign) + len(idx_malignant)
    print(f"Original Train: Normal={len(idx_normal)}, Benign={len(idx_benign)}, Malignant={len(idx_malignant)}")
    
    # Sample random Normal indices to match sick count (or slightly more, e.g. 1.5x)
    n_normal_keep = int(n_sick * 1.5) 
    idx_normal_subset = random.sample(idx_normal, min(n_normal_keep, len(idx_normal)))
    
    # Combine
    train_indices = idx_benign + idx_malignant + idx_normal_subset
    random.shuffle(train_indices) # Shuffle now
    
    print(f"Balanced Subset: Normal={len(idx_normal_subset)} (from {len(idx_normal)}), Sick={n_sick}")
    print(f"Total Train Size for Fine-Tuning: {len(train_indices)}")
    
    train_subset = Subset(train_ds, train_indices)
    
    # Update Dataloaders dictionary
    dataloaders = {
        'train': DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4),
        'test': DataLoader(image_datasets['test'], batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    }
    
    dataset_sizes = {'train': len(train_subset), 'test': len(image_datasets['test'])}
    class_names = image_datasets['train'].classes
    
    print(f"Classes: {class_names}")
    print(f"Train size: {dataset_sizes['train']}")
    print(f"Test size: {dataset_sizes['test']}")

    # Model (ResNet50)
    model = models.resnet50(weights='IMAGENET1K_V1')
    num_ftrs = model.fc.in_features
    # Binary or 3-class? 
    # Folders are: benign, malignant, normal. So 3 classes.
    model.fc = nn.Linear(num_ftrs, len(class_names)) 
    
    model = model.to(device)

    # 4. Load Existing Weights (Fine-Tuning)
    # If we have a good model, load it to start from 95% acc
    save_path = os.path.join(os.path.dirname(data_dir), '..', 'classifier_patches_best.pth')
    if os.path.exists(save_path):
        print(f"Loading existing weights from {save_path} for Fine-Tuning...")
        model.load_state_dict(torch.load(save_path))

        # FREEZE BACKBONE for speed!
        print("Freezing ResNet backbone layers...")
        for param in model.parameters():
            param.requires_grad = False
        
        # Unfreeze Head
        for param in model.fc.parameters():
            param.requires_grad = True

    # 5. Weighted Loss (Crucial for Imbalance)
    # Normal: ~77k, Benign: ~1.7k, Malignant: ~2k
    # Weights ~ Inverse frequency
    # Normal=1.0
    # Benign ~ 77/1.7 ~ 45
    # Malignant ~ 77/2 ~ 38
    # Let's be conservative: Benign=10, Malignant=10, Normal=1
    # Classes are: ['benign', 'malignant', 'normal']
    # Let's keep Class Weights but make them milder since dataset is balanced now
    # Or remove weights entirely?
    # Since we balanced the dataset (1.5 Normal : 1 Sick), weights can be closer to 1.
    # But let's keep a small boost for Malignant.
    # Old weights: [10, 10, 1].
    # New weights: Maybe [2, 2, 1] to emphasize Recall.
    weights = torch.tensor([2.0, 3.0, 1.0]).to(device)
    print(f"Using Adjusted Class Weights for Balanced Set: {weights}")
    
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Training Loop
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    for epoch in range(NUM_EPOCHS):
        print(f'Epoch {epoch}/{NUM_EPOCHS - 1}')
        print('-' * 10)

        for phase in ['train', 'test']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            # Iterate over data.
            for inputs, labels in tqdm(dataloaders[phase], desc=phase):
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            if phase == 'test' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
                torch.save(model.state_dict(), os.path.join(os.path.dirname(data_dir), '..', 'classifier_patches_best.pth'))

    print(f'Best val Acc: {best_acc:4f}')
    
    # Save final
    torch.save(best_model_wts, os.path.join(os.path.dirname(data_dir), '..', 'classifier_patches_best.pth'))
    print("Model saved.")

if __name__ == '__main__':
    train_classifier_patches()
