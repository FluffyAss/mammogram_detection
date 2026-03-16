import os
import cv2
import numpy as np
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
from src.utils.config import DDSM_RAW_DIR, PROCESSED_DATA_DIR, DDSM_META_FILE
from src.data.datasets.ddsm import CBISDDSMDataset
from src.utils.cleaning import clean_breast_mask

# Define Output Directory
CLEAN_DATA_DIR = os.path.join(PROCESSED_DATA_DIR, 'clean_full_dataset')
os.makedirs(CLEAN_DATA_DIR, exist_ok=True)

def process_one_sample(args):
    """
    Worker function to process a single sample.
    Args:
        args (tuple): (sample_dict, split_name)
    Returns:
        tuple: (label_name, status_code) 
               status_code: 0=Success, 1=Empty, 2=Error
    """
    sample, split_name = args
    
    img_path = sample['image_path']
    label_idx = sample['label'] # 0=Normal, 1=Benign, 2=Malignant
    
    # Map label idx to name
    if label_idx == 2:
        label_name = 'malignant'
    elif label_idx == 1:
        label_name = 'benign'
    else:
        label_name = 'normal'
        
    # Create output dir (Thread-safe os.makedirs exists, but we pre-create mainly)
    save_dir = os.path.join(CLEAN_DATA_DIR, split_name, label_name)
    os.makedirs(save_dir, exist_ok=True)
    
    # Determine filename
    filename = os.path.basename(img_path)
    # Handle duplicate filenames across folders by prefixing row_id
    save_name = f"{sample['row_id']}_{filename}"
    save_path = os.path.join(save_dir, save_name)
    
    if os.path.exists(save_path):
        return (label_name, 0) # Already done
        
    # Load Raw
    img = cv2.imread(img_path)
    if img is None:
        return (label_name, 2)
        
    # Clean
    try:
        cleaned = clean_breast_mask(img)
        if cleaned is None or cleaned.size == 0:
            return (label_name, 1) # Empty result
            
        cv2.imwrite(save_path, cleaned)
        return (label_name, 0) # Success
    except Exception:
        return (label_name, 2) # Error

def process_split(csv_path, split_name):
    print(f"\nProcessing {split_name} split from {csv_path}...")
    
    if not os.path.exists(csv_path):
        print(f"Warning: Metadata file not found: {csv_path}")
        return

    # Use dataset class just for path resolution logic (dry run)
    dataset = CBISDDSMDataset(metadata_file=csv_path, root_dir=DDSM_RAW_DIR)
    
    # Prepare arguments for workers
    task_args = [(sample, split_name) for sample in dataset.samples]
    
    # Counters
    counts = {'benign': 0, 'malignant': 0, 'normal': 0}
    errors = 0
    empty = 0
    
    # Run in parallel
    # Use max_workers = CPU counts (usually optimal for CPU-bound tasks)
    max_workers = os.cpu_count()
    print(f"Starting parallel processing with {max_workers} workers...")
    
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        results = list(tqdm(executor.map(process_one_sample, task_args), total=len(task_args), desc=f"Cleaning {split_name}"))
        
    # Aggregate results
    for label, status in results:
        if status == 0:
            counts[label] += 1
        elif status == 1:
            empty += 1
        else:
            errors += 1
            
    print(f"Completed {split_name}. Counts: {counts}. Skipped (Empty): {empty}. Errors: {errors}")

if __name__ == "__main__":
    csv_dir = os.path.dirname(DDSM_META_FILE)
    
    # 1. Mass Training
    process_split(os.path.join(csv_dir, 'mass_case_description_train_set.csv'), 'train')
    
    # 2. Calc Training (Add to train)
    process_split(os.path.join(csv_dir, 'calc_case_description_train_set.csv'), 'train')
    
    # 3. Mass Test
    process_split(os.path.join(csv_dir, 'mass_case_description_test_set.csv'), 'test')
    
    # 4. Calc Test (Add to test)
    process_split(os.path.join(csv_dir, 'calc_case_description_test_set.csv'), 'test')
