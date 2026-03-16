import os
import random
import cv2
import matplotlib.pyplot as plt
import sys

# Add project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils.config import PROCESSED_DATA_DIR

def debug_yolo_labels():
    print("Debugging YOLO Labels (Ground Truth)...")
    
    yolo_root = os.path.join(PROCESSED_DATA_DIR, 'yolo_dataset')
    img_dir = os.path.join(yolo_root, 'images', 'train')
    lbl_dir = os.path.join(yolo_root, 'labels', 'train')
    
    if not os.path.exists(img_dir):
        print(f"Error: Directory not found {img_dir}")
        return
        
    # Get random files
    files = [f for f in os.listdir(img_dir) if f.endswith('.jpg')]
    if not files:
        print("No training images found.")
        return
        
    random.shuffle(files)
    selected = files[:6]
    
    plt.figure(figsize=(15, 10))
    
    for i, filename in enumerate(selected):
        # Image
        img_path = os.path.join(img_dir, filename)
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        
        # Label
        lbl_filename = filename.replace('.jpg', '.txt')
        lbl_path = os.path.join(lbl_dir, lbl_filename)
        
        boxes = []
        if os.path.exists(lbl_path):
            with open(lbl_path, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    # class x_center y_center w h
                    parts = line.strip().split()
                    if len(parts) == 5:
                        cls, xc, yc, w, h = map(float, parts)
                        boxes.append((xc, yc, w, h))
        
        # Draw Boxes
        for (xc, yc, w, h) in boxes:
            # Convert back to pixels
            x1 = int((xc - w/2) * W)
            y1 = int((yc - h/2) * H)
            x2 = int((xc + w/2) * W)
            y2 = int((yc + h/2) * H)
            
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2) # Green box
            
        plt.subplot(2, 3, i+1)
        plt.imshow(img)
        plt.axis('off')
        plt.title(f"{filename}\nBoxes: {len(boxes)}")
        
    plt.tight_layout()
    save_path = 'debug_yolo_labels.png'
    plt.savefig(save_path)
    print(f"Saved label visualization to {save_path}")

if __name__ == "__main__":
    debug_yolo_labels()
