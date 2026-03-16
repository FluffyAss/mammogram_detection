from ultralytics import YOLO
import os

def train_yolo_patches():
    # Load a model (Upgrade to Medium for better accuracy on high-end GPU)
    model = YOLO('yolov8m.pt') 

    # Train the model
    # RTX 5070 (12GB) can handle Medium with Batch 32-64
    
    # Fix path from src/training/ to src/data/
    # If running from project root, use absolute path to be safe
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    yaml_path = os.path.join(project_root, "src", "data", "ddsm_patches.yaml")
    
    print(f"Starting YOLOv8 (Medium) training on PATCHES...")
    results = model.train(
        data=yaml_path,
        epochs=30,
        imgsz=512,
        batch=16,            # Reduced batch to fit 12GB VRAM with "Medium" model
        name='yolo_patches_medium_run',
        project='src/training/runs/detect',
        device=0,
        patience=10,
        cache=False,         # RAM is full, so keep False
        workers=4            # Reduce workers to save RAM
    )
    
    print("Training Complete.")

if __name__ == '__main__':
    train_yolo_patches()
