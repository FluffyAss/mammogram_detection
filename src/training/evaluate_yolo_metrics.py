from ultralytics import YOLO
import os
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils.config import PROCESSED_DATA_DIR

def evaluate_yolo_metrics():
    print("Evaluating YOLO Metrics (mAP, Precision, Recall)...")
    
    # Path to best model
    # Assuming standard run structure
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 
                              'runs', 'detect', 'ddsm_yolo_run', 'weights', 'best.pt')
    
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return

    model = YOLO(model_path)
    
    # Validation Data YAML
    yaml_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                             'data', 'ddsm_patches.yaml')
    
    if not os.path.exists(yaml_path):
        print(f"Error: YAML config not found at {yaml_path}")
        return

    # Run Validation
    metrics = model.val(data=yaml_path, split='val')
    
    print("\n=== YOLO Validation Results ===")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    
if __name__ == "__main__":
    evaluate_yolo_metrics()
