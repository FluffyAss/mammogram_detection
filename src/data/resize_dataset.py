import os
import cv2
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
from src.utils.config import PROCESSED_DATA_DIR

# Define Paths
INPUT_DIR = os.path.join(PROCESSED_DATA_DIR, 'clean_full_dataset')
OUTPUT_DIR = os.path.join(PROCESSED_DATA_DIR, 'clean_full_dataset_512')

TARGET_SIZE = (512, 512)

def process_image(args):
    """
    Worker function to resize one image.
    Args:
        args (tuple): (input_path, output_path)
    Returns:
        int: 0=Success, 1=Error, 2=Exists
    """
    input_path, output_path = args
    
    if os.path.exists(output_path):
        return 2

    img = cv2.imread(input_path)
    if img is None:
        return 1
    
    try:
        resized = cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_AREA)
        cv2.imwrite(output_path, resized)
        return 0
    except Exception:
        return 1

def process_dataset():
    if not os.path.exists(INPUT_DIR):
        print(f"Error: Input directory not found: {INPUT_DIR}")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    tasks = []
    
    # Walk through input directory
    print("Scanning files...")
    for root, dirs, files in os.walk(INPUT_DIR):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                input_path = os.path.join(root, file)
                
                # Mirror structure
                rel_path = os.path.relpath(root, INPUT_DIR)
                output_folder = os.path.join(OUTPUT_DIR, rel_path)
                os.makedirs(output_folder, exist_ok=True)
                
                output_path = os.path.join(output_folder, file)
                tasks.append((input_path, output_path))
                
    print(f"Found {len(tasks)} images. Starting resize to {TARGET_SIZE}...")
    
    # Parallel Processing
    max_workers = os.cpu_count()
    completed = 0
    errors = 0
    skipped = 0
    
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        results = list(tqdm(executor.map(process_image, tasks), total=len(tasks), desc="Resizing"))
        
    for res in results:
        if res == 0:
            completed += 1
        elif res == 1:
            errors += 1
        else:
            skipped += 1
            
    print(f"Done! Resized: {completed}, Skipped: {skipped}, Errors: {errors}")
    print(f"Saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    process_dataset()
