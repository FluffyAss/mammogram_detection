from ultralytics import YOLO
import os
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.utils.config import PROCESSED_DATA_DIR

def train_yolo():
    print("Starting YOLOv8 Training...")
    
    # 1. Setup Paths
    dataset_yaml = os.path.join(PROCESSED_DATA_DIR, 'yolo_dataset', 'data.yaml')
    if not os.path.exists(dataset_yaml):
        print(f"Error: Dataset YAML not found at {dataset_yaml}")
        return

    # 2. Initialize Model
    # Load a pre-trained YOLOv8n model (nano version for speed)
    model = YOLO('yolov8n.pt') 

    # 3. Train
    # epochs=50 is a good starting point for transfer learning
    # imgsz=640 is standard for YOLO
    results = model.train(
        data=dataset_yaml,
        epochs=50,
        imgsz=640,
        batch=16,
        name='ddsm_yolo_run', # Name of the run folder
        device=0, # Use GPU 0
        patience=10, # Early stopping
        exist_ok=True, # Overwrite existing run
        cache=False, # Disable RAM caching to save memory (Fix for 20GB+ usage)
        workers=4 # Limit dataloader workers
    )
    
    print("Training Complete!")
    print(f"Best model saved at: runs/detect/ddsm_yolo_run/weights/best.pt")

if __name__ == "__main__":
    train_yolo()
