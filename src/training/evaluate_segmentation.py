import torch
from torch.utils.data import DataLoader, random_split
import os
import matplotlib.pyplot as plt
plt.switch_backend('Agg') # Prevent showing windows
import numpy as np

from src.models.attention_unet import AttentionUNet
from src.data.factory import get_dataset
from src.models.unet import UNet
from src.utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR, BATCH_SIZE, RANDOM_SEED

def evaluate_segmentation():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. Load Dataset
    print("Loading dataset...")
    # Use factory
    dataset = get_dataset(transform=None)
    
    val_percent = 0.2
    
    # Patient-aware split (same as training)
    if hasattr(dataset, 'samples'):
        # Extract Patient IDs
        patient_ids = []
        for s in dataset.samples:
            if hasattr(dataset, 'meta_df'):
                 row = dataset.meta_df.iloc[s['row_id']]
                 patient_ids.append(row['patient_id']) 
            else:
                 patient_ids.append(s['row_id'])

        unique_patients = sorted(list(set(patient_ids)))
        n_val_patients = int(len(unique_patients) * val_percent)
        
        # Shuffle patients
        np.random.seed(RANDOM_SEED)
        val_patients = set(np.random.choice(unique_patients, n_val_patients, replace=False))
        
        val_indices = [i for i, pid in enumerate(patient_ids) if pid in val_patients]
        
        print(f"Patient-aware split: {len(val_indices)} val samples for evaluation.")
        
        from torch.utils.data import Subset
        val_set = Subset(dataset, val_indices)
    else:
        # Fallback
        n_val = int(len(dataset) * val_percent)
        n_train = len(dataset) - n_val
        _, val_set = random_split(dataset, [n_train, n_val], generator=torch.Generator().manual_seed(RANDOM_SEED))

    val_loader = DataLoader(val_set, batch_size=1, shuffle=True) # Batch size 1 for easy plotting

    # 2. Load Model
    print("Loading model...")
    model = AttentionUNet(n_channels=1, n_classes=1).to(device)
    model_path = os.path.join(PROCESSED_DATA_DIR, 'unet_final.pth')
    
    if not os.path.exists(model_path):
        # Look for checkpoints if final not found
        checkpoint_dir = os.path.join(PROCESSED_DATA_DIR, 'checkpoints')
        if os.path.exists(checkpoint_dir) and len(os.listdir(checkpoint_dir)) > 0:
             # Find latest checkpoint
             checkpoints = sorted([f for f in os.listdir(checkpoint_dir) if f.startswith('unet_epoch_')])
             if checkpoints:
                 model_path = os.path.join(checkpoint_dir, checkpoints[-1])
                 print(f"Warning: 'unet_final.pth' not found. Using latest checkpoint: {model_path}")
             else:
                 print(f"Error: Model not found at {model_path} and no checkpoints found.")
                 return
        else:
            print(f"Error: Model not found at {model_path}")
            return

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 3. Visualize Predictions
    num_samples = 5
    print(f"Visualizing {num_samples} samples...")
    
    plt.figure(figsize=(15, 5*num_samples))
    
    count = 0
    with torch.no_grad():
        for i, (image, mask, label) in enumerate(val_loader):
            # Filter for samples that actually have a nodule (mask is not all empty) for better visualization
            # We want to see if it detects REAL tumors.
            if mask.sum() == 0 and count < 3: # Skip first few normal images to find tumors
                continue
            
            image = image.to(device)
            mask = mask.to(device)
            
            # Predict
            pred_logits = model(image)
            pred_probs = torch.sigmoid(pred_logits)
            
            print(f"Sample {count}: Max Prob: {pred_probs.max().item():.4f}, Mean Prob: {pred_probs.mean().item():.4f}")
            
            # Restore standard threshold
            pred_mask = (pred_probs > 0.5).float()
            
            # Move to CPU for plotting
            img_np = image.cpu().numpy().squeeze()
            mask_np = mask.cpu().numpy().squeeze()
            pred_np = pred_mask.cpu().numpy().squeeze()
            
            # Plot
            plt.subplot(num_samples, 3, count*3 + 1)
            plt.imshow(img_np, cmap='gray')
            plt.title(f"Original (Label: {label.item()})")
            plt.axis('off')
            
            plt.subplot(num_samples, 3, count*3 + 2)
            plt.imshow(mask_np, cmap='gray')
            plt.title("Ground Truth")
            plt.axis('off')

            plt.subplot(num_samples, 3, count*3 + 3)
            plt.imshow(pred_np, cmap='gray')
            plt.title("Prediction")
            plt.axis('off')
            
            count += 1
            if count >= num_samples:
                break
    
    save_path = 'segmentation_results.png'
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Saved visualization to {save_path}")

if __name__ == "__main__":
    evaluate_segmentation()
