import torch
from torch.utils.data import Dataset, ConcatDataset
import os
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.data.datasets.mias import MammogramDataset
from src.data.datasets.ddsm import CBISDDSMDataset
from src.utils.config import RAW_DATA_DIR, META_FILE_PATH, DDSM_RAW_DIR, DDSM_META_FILE

def get_combined_dataset(transform=None):
    """
    Returns a ConcatDataset of MIAS and DDSM.
    Crucially, this mixes:
    - MIAS: Source of 'Normal' (Class 0) + 'Benign/Malignant' (Film style)
    - DDSM: Source of 'Benign/Malignant' (Digital style)
    
    This helps the model learn to ignore artifacts (Film vs Digital) and focus on pathology,
    while finally giving DDSM training some 'Normal' examples to reduce False Positives.
    """
    
    print("Initializing Combined Dataset (Fusion)...")
    
    # 1. Load MIAS (The "Healthy" Donor + Film Pathology)
    # Check if MIAS exists
    mias_root = os.path.join(RAW_DATA_DIR, 'miasdb1.21')
    if not os.path.exists(mias_root):
        print(f"Error: MIAS root not found at {mias_root}")
        return None
        
    ds_mias = MammogramDataset(metadata_file=META_FILE_PATH, root_dir=mias_root, transform=transform)
    print(f"Loaded MIAS: {len(ds_mias)} samples.")
    
    # 2. Load DDSM (The "Pathology" Donor + Digital Pathology)
    ds_ddsm = CBISDDSMDataset(metadata_file=DDSM_META_FILE, root_dir=DDSM_RAW_DIR, transform=transform)
    print(f"Loaded DDSM: {len(ds_ddsm)} samples.")
    
    # 3. Fuse
    combined_ds = ConcatDataset([ds_mias, ds_ddsm])
    print(f"Total Combined Samples: {len(combined_ds)}")
    
    return combined_ds
