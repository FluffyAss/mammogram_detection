import sys
import os
import torch
import cv2
import numpy as np

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.datasets.ddsm import CBISDDSMDataset
from src.utils.config import DDSM_META_FILE, DDSM_RAW_DIR

def test_loader():
    print(f"Testing CBISDDSMDataset...")
    print(f"Meta File: {DDSM_META_FILE}")
    print(f"Root Dir: {DDSM_RAW_DIR}")
    
    try:
        dataset = CBISDDSMDataset(metadata_file=DDSM_META_FILE, root_dir=DDSM_RAW_DIR, transform=None)
    except Exception as e:
        print(f"Failed to initialize dataset: {e}")
        return

    print(f"Dataset length: {len(dataset)}")
    
    if len(dataset) == 0:
        print("Dataset is empty! Check mappings.")
        return

    # Test loading a few samples
    for i in range(min(5, len(dataset))):
        print(f"\n--- Sample {i} ---")
        try:
            image, mask, label = dataset[i]
            print(f"Image shape: {image.shape}")
            print(f"Mask shape: {mask.shape}")
            print(f"Label: {label}")
            
            # Verify values
            print(f"Image max: {image.max()}, min: {image.min()}")
            print(f"Mask max: {mask.max()}, unique: {torch.unique(mask)}")
            
        except Exception as e:
            print(f"Error loading sample {i}: {e}")

if __name__ == "__main__":
    test_loader()
