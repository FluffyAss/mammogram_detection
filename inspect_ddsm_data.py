import torch
import numpy as np
import matplotlib.pyplot as plt
import cv2
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data.factory import get_dataset

def inspect_data(num_samples=5):
    print("Loading dataset for inspection...")
    # Force DDSM dataset
    # We need to make sure config.DATASET_NAME is 'DDSM' or we just import class directly
    # Easier to just use factory if config is set, but let's be safe and import DDSM directly 
    # to avoid config issues if user didn't change it back.
    
    from src.data.datasets.ddsm import CBISDDSMDataset
    from src.utils.config import DDSM_META_FILE, DDSM_RAW_DIR
    
    dataset = CBISDDSMDataset(metadata_file=DDSM_META_FILE, root_dir=DDSM_RAW_DIR, transform=None)
    
    print(f"Dataset size: {len(dataset)}")
    
    # 2. Filter for Malignant cases (Label = 2)
    malignant_indices = []
    for i in range(len(dataset)):
        # dataset.samples is a list of dicts, faster to check that than load images
        if dataset.samples[i]['label'] == 2:
            malignant_indices.append(i)
            
    print(f"Found {len(malignant_indices)} Malignant cases.")
    
    # Select random samples
    if len(malignant_indices) < num_samples:
        selected_indices = malignant_indices
    else:
        selected_indices = np.random.choice(malignant_indices, num_samples, replace=False)
        
    # Plot
    plt.figure(figsize=(15, 5*num_samples))
    
    for idx, i in enumerate(selected_indices):
        image, mask, label = dataset[i]
        
        # Convert to numpy and standard format
        img_np = image.squeeze().numpy() # (H, W)
        mask_np = mask.squeeze().numpy() # (H, W)
        
        # Create Overlay
        # Normalize image to 0-255 for cv2
        img_vis = (img_np * 255).astype(np.uint8)
        img_color = cv2.cvtColor(img_vis, cv2.COLOR_GRAY2RGB)
        
        # Create mask overlay (Red)
        heatmap = np.zeros_like(img_color)
        heatmap[:, :, 0] = (mask_np * 255).astype(np.uint8) # Red channel
        
        # Blend
        overlay = cv2.addWeighted(img_color, 0.7, heatmap, 0.3, 0)
        
        # 1. Original
        plt.subplot(num_samples, 3, idx*3 + 1)
        plt.imshow(img_np, cmap='gray')
        plt.title(f"Original (Idx: {i})")
        plt.axis('off')
        
        # 2. Mask
        plt.subplot(num_samples, 3, idx*3 + 2)
        plt.imshow(mask_np, cmap='gray')
        plt.title(f"Target Mask (Unique: {np.unique(mask_np)})")
        plt.axis('off')
        
        # 3. Overlay
        plt.subplot(num_samples, 3, idx*3 + 3)
        plt.imshow(overlay)
        plt.title("Overlay (Red = Mask)")
        plt.axis('off')
        
    plt.tight_layout()
    save_path = 'ddsm_malignant_check.png'
    plt.savefig(save_path)
    print(f"Saved inspection to {save_path}")

if __name__ == "__main__":
    inspect_data()
