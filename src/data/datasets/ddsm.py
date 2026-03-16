import os
import pandas as pd
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
from src.utils.config import DDSM_RAW_DIR, IMG_SIZE

class CBISDDSMDataset(Dataset):
    """
    Dataset class for loading CBIS-DDSM mammogram images and masks.
    Uses 'dicom_info.csv' to map UIDs from technical paths to physical JPEG files.
    """
    def __init__(self, metadata_file, root_dir=DDSM_RAW_DIR, transform=None):
        """
        Args:
            metadata_file (string): Path to 'mass_case_description_train_set.csv' (or test).
            root_dir (string): Root directory where 'jpeg' folder is located.
            transform (callable, optional): Transformations (augmentations) to apply.
        """
        self.root_dir = root_dir
        self.transform = transform
        
        # Load the main metadata (cases)
        # Filters to make sure keys exist
        self.meta_df = pd.read_csv(metadata_file)
        
        # Prepare valid samples
        self.samples = []
        self._prepare_samples()
        
        print(f"Loaded {len(self.samples)} valid samples from {len(self.meta_df)} entries.")

    def _prepare_samples(self):
        """
        Iterates over metadata and finds corresponding images in filesystem.
        """
        print(f"DEBUG: Processing {len(self.meta_df)} metadata rows.")
        
        jpeg_root = os.path.join(self.root_dir, 'jpeg')
        if not os.path.exists(jpeg_root):
            print(f"ERROR: JPEG root not found: {jpeg_root}")
            return

        for idx, row in tqdm(self.meta_df.iterrows(), total=len(self.meta_df), desc="Scanning dataset"):
            try:
                # Extract UIDs (Folder/Study/Series/SOP/file) -> We need SOP UID (Index 2)
                # Path: Mass-Training_P_00001_LEFT_CC/1.3.6.../1.3.6.../000000.dcm
                img_path_raw = row['image file path']
                img_files = img_path_raw.strip().split('/')
                # If path has enough components, assume UID at index 2
                if len(img_files) >= 3:
                    img_uid = img_files[2] 
                else: 
                    continue
                
                mask_path_raw = row['ROI mask file path']
                mask_files = mask_path_raw.strip().split('/')
                if len(mask_files) >= 3:
                    mask_uid = mask_files[2]
                else:
                    continue
                
                # Verify existence and find actual filename
                img_dir = os.path.join(jpeg_root, img_uid)
                mask_dir = os.path.join(jpeg_root, mask_uid)
                
                img_real_path = self._find_first_image(img_dir)
                mask_real_path = self._find_first_image(mask_dir)
                
                if img_real_path and mask_real_path:
                    # Determine Label
                    # Mias uses: 0=Norm, 1=Benign, 2=Malignant.
                    # DDSM pathology: MALIGNANT, BENIGN, BENIGN_WITHOUT_CALLBACK
                    pathology = row['pathology']
                    label = 0
                    
                    if 'MALIGNANT' in pathology:
                        label = 2
                    elif 'BENIGN_WITHOUT_CALLBACK' in pathology:
                        label = 0 # Treated as Normal / No Action
                    elif 'BENIGN' in pathology:
                        label = 1 # Benign needing callback
                    
                    self.samples.append({
                        'image_path': img_real_path,
                        'mask_path': mask_real_path,
                        'label': label,
                        'row_id': idx
                    })
                # else:
                #    print(f"DEBUG: Missing file for row {idx}. UID: {img_uid}")

            except Exception as e:
                # print(f"Skipping row {idx} due to error: {e}")
                continue

    def _find_first_image(self, directory):
        """Finds the first .jpg file in the directory. Uses heuristics to prefer binary masks."""
        if not os.path.exists(directory):
            return None
        
        jpg_files = [os.path.join(directory, f) for f in os.listdir(directory) if f.lower().endswith('.jpg')]
        
        if not jpg_files:
            return None
            
        if len(jpg_files) == 1:
            return jpg_files[0]
            
        # If multiple files, heuristic: Find the one with fewest unique values (binary mask)
        candidates = []
        for f in jpg_files:
            try:
                # Read small (thumbnail load if possible, but cv2 needs full read)
                img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
                if img is None: continue
                
                # Fast check: unique values?
                # A binary mask should have 1-2. A crop should have >50.
                unique_count = len(np.unique(img))
                candidates.append((f, unique_count))
            except Exception:
                continue
                
        if not candidates:
            return jpg_files[0] # Fallback
            
        # Sort by unique values ascending
        candidates.sort(key=lambda x: x[1])
        
        # Pick the one with fewest unique values (likely binary mask)
        best_file, best_unique = candidates[0]
        
        # print(f"DEBUG: Found multiple images in {directory}. Selected {os.path.basename(best_file)} (Unique: {best_unique})")
        return best_file

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
            
        sample_info = self.samples[idx]
        
        # 1. Try Loading from Offline Cache first (Fastest) - CLEAN CACHE
        from src.utils.config import PROCESSED_DATA_DIR
        clean_cache_dir = os.path.join(PROCESSED_DATA_DIR, 'ddsm_clean_cache')
        clean_img_path = os.path.join(clean_cache_dir, 'images', f"{sample_info['row_id']}.png")
        clean_mask_path = os.path.join(clean_cache_dir, 'masks', f"{sample_info['row_id']}.png")
        
        loaded_clean = False
        
        if os.path.exists(clean_img_path) and os.path.exists(clean_mask_path):
            try:
                image = cv2.imread(clean_img_path, cv2.IMREAD_GRAYSCALE)
                mask = cv2.imread(clean_mask_path, cv2.IMREAD_GRAYSCALE)
                if image is not None and mask is not None:
                    loaded_clean = True
            except Exception:
                pass
        
        loaded_from_raw_cache = False
        if not loaded_clean:
            # Fallback to old cache (resized but not cleaned)
            cache_dir = os.path.join(PROCESSED_DATA_DIR, 'ddsm_cache')
            img_cache_path = os.path.join(cache_dir, 'images', f"{sample_info['row_id']}.png")
            mask_cache_path = os.path.join(cache_dir, 'masks', f"{sample_info['row_id']}.png")
            
            if os.path.exists(img_cache_path) and os.path.exists(mask_cache_path):
                image = cv2.imread(img_cache_path, cv2.IMREAD_GRAYSCALE)
                mask = cv2.imread(mask_cache_path, cv2.IMREAD_GRAYSCALE)
                loaded_from_raw_cache = True
            else:
                # Fallback to slow raw loading
                image = cv2.imread(sample_info['image_path'], cv2.IMREAD_GRAYSCALE)
                mask = cv2.imread(sample_info['mask_path'], cv2.IMREAD_GRAYSCALE)
    
        # Handle missing files gracefully
        if image is None:
            image = np.zeros(IMG_SIZE, dtype=np.uint8)
            
        if mask is None:
            mask = np.zeros_like(image, dtype=np.uint8)

        # --- ON-THE-FLY CLEANING & CACHING ---
        if not loaded_clean:
            from src.utils.cleaning import clean_breast_mask
            try:
                # Apply Cleaning
                cleaned_img, cleaned_mask = clean_breast_mask(image, mask)
                
                if cleaned_img is not None and cleaned_img.size > 0:
                    image = cleaned_img
                    mask = cleaned_mask
                    
                    # Resize to target size (ResNet expects 224 or 512, let's stick to IMG_SIZE from config)
                    image = cv2.resize(image, IMG_SIZE)
                    mask = cv2.resize(mask, IMG_SIZE, interpolation=cv2.INTER_NEAREST)
                    
                    # Save to Clean Cache
                    os.makedirs(os.path.dirname(clean_img_path), exist_ok=True)
                    os.makedirs(os.path.dirname(clean_mask_path), exist_ok=True)
                    cv2.imwrite(clean_img_path, image)
                    cv2.imwrite(clean_mask_path, mask)
                    
            except Exception as e:
                # Fallback to original if cleaning fails
                print(f"Preprocessing failed for {sample_info['row_id']}: {e}")
                pass

        # If loaded from raw cache (resized) but cleaning failed or was skipped above?
        # Any path that didn't go through the clean+save block needs check.
        # But wait, if !loaded_clean, we try cleaning. If cleaning succeeds, we resize and save.
        # If cleaning fails, we fall through with original image.
        
        # Ensure consistent size if we fell through without cleaning/resizing
        if not loaded_clean and (image.shape[:2] != IMG_SIZE):
             image = cv2.resize(image, IMG_SIZE)
             mask = cv2.resize(mask, IMG_SIZE, interpolation=cv2.INTER_NEAREST)
             
        # 3. Apply Transforms (Albumentations)
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
            
        # 4. Normalize and convert to Tensor
        if not isinstance(image, torch.Tensor):
            # Normalization 0-1
            image = image.astype(np.float32) / 255.0
            mask = mask.astype(np.float32) / 255.0
            
            # Threshold mask
            mask = (mask > 0.5).astype(np.float32)
            
            # Add Channel Dimension (1, H, W)
            if len(image.shape) == 2:
                image = np.expand_dims(image, axis=0) # (1, H, W)
            elif len(image.shape) == 3:
                # PyTorch expects (C, H, W), but OpenCV gives (H, W, C)
                image = np.transpose(image, (2, 0, 1))

            if len(mask.shape) == 2:
                mask = np.expand_dims(mask, axis=0)
            elif len(mask.shape) == 3:
                mask = np.transpose(mask, (2, 0, 1))
                
            image = torch.from_numpy(image)
            mask = torch.from_numpy(mask)
            
        label = torch.tensor(sample_info['label'], dtype=torch.long)
        
        return image, mask, label
