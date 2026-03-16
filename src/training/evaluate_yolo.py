from ultralytics import YOLO
import os
import random
import matplotlib.pyplot as plt
import cv2
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils.config import PROCESSED_DATA_DIR

def evaluate_yolo():
    print("Evaluating YOLO Model...")
    
    # 1. Load Model
    # Path to best model from training run (Found in src/training/runs)
    # The training script was run effectively creating runs inside src/training (or relative to execution)
    # Correct path based on 'find' result: src/training/runs/detect/ddsm_yolo_run/weights/best.pt
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 
                              'runs', 'detect', 'ddsm_yolo_run', 'weights', 'best.pt')
    
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        print("Make sure training is complete!")
        return
        
    model = YOLO(model_path)
    
    # 2. Get Validation Images
    val_dir = os.path.join(PROCESSED_DATA_DIR, 'yolo_dataset', 'images', 'val')
    if not os.path.exists(val_dir):
        print("Validation directory not found.")
        return
        
    image_files = [os.path.join(val_dir, f) for f in os.listdir(val_dir) if f.endswith('.jpg')]
    
    if not image_files:
        print("No images found in validation set.")
        return
        
    # Select 6 random images
    selected_images = random.sample(image_files, min(6, len(image_files)))
    
    # 3. Predict & Plot
    plt.figure(figsize=(15, 10))
    
    for i, img_path in enumerate(selected_images):
        # Run inference
        results = model(img_path)
        
        # Plot result from ultralytics (returns annotated image as numpy array)
        res_plotted = results[0].plot()
        
        # Convert BGR to RGB for matplotlib
        res_rgb = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)
        
        plt.subplot(2, 3, i+1)
        plt.imshow(res_rgb)
        plt.axis('off')
        plt.title(f"Sample {i+1}")
        
    plt.tight_layout()
    save_path = 'yolo_evaluation.png'
    plt.savefig(save_path)
    print(f"Saved evaluation visualization to {save_path}")

if __name__ == "__main__":
    evaluate_yolo()
