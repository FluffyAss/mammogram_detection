import zipfile
import os
import sys

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(PROJECT_ROOT)

from src.utils.config import DDSM_RAW_DIR

def unzip_dataset():
    zip_path = os.path.join(PROJECT_ROOT, 'data', 'raw', 'jpeg.zip')
    
    if not os.path.exists(zip_path):
        print(f"Error: Zip file not found at {zip_path}")
        return

    # Extract to DDSM_RAW_DIR (src/utils/config.py)
    # DDSM_RAW_DIR should point to something like `data/raw/cbis-ddsm`
    target_dir = DDSM_RAW_DIR
    
    # Ensure target dir exists
    os.makedirs(target_dir, exist_ok=True)
    
    print(f"Extracting {zip_path} to {target_dir}...")
    
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(target_dir)
        
    print("Extraction complete!")
    print(f"Checking folders in {target_dir}...")
    print(os.listdir(target_dir))
    
    # Verify 'jpeg' folder exists
    jpeg_dir = os.path.join(target_dir, 'jpeg')
    if os.path.exists(jpeg_dir):
        print("Success: 'jpeg' folder found.")
    else:
        print("Warning: 'jpeg' folder not found directly. Check if it's nested.")

if __name__ == "__main__":
    unzip_dataset()
