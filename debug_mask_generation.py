import cv2
import os
import matplotlib.pyplot as plt
import numpy as np
from src.utils.config import RAW_DATA_DIR

def debug_mask_alignment():
    # 1. Pick a file known to have a tumor (from Info.txt)
    # mdb028 F CIRC M 338 314 56
    ref_id = 'mdb028'
    coords = (338, 314) # x, y (Note: MIAS coords are x=col, y=row. OpenCV is (x,y))
    radius = 56
    
    # scan dir for filename
    img_dir = os.path.join(RAW_DATA_DIR, 'miasdb1.21')
    filename = None
    if os.path.exists(img_dir):
        for fname in os.listdir(img_dir):
            if fname.startswith(ref_id):
                filename = fname
                break
    
    if not filename:
        print("File not found")
        return

    path = os.path.join(img_dir, filename)
    print(f"Checking {path}")
    
    # Load original
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    print(f"Original Shape: {img.shape}")
    
    # Load original
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    h_orig, w_orig = img.shape
    print(f"Original Shape: {h_orig}x{w_orig}")
    
    # Hypotheses
    # Mini-MIAS is 1024x1024.
    # Info.txt coords are typicaly x, y in that 1024 space.
    
    # Scale calculation
    # Assume the image was resized preserving aspect ratio to fit 1024?
    # Or simply scaled by height?
    scale_y = h_orig / 1024.0
    # For X, we assume similar scale?
    scale_x = w_orig / 1024.0 # Likely wrong if padded? Let's try simple stretch first.
    
    variants = []
    
    # 1. Simple Scale
    nx1 = int(coords[0] * (w_orig / 1024.0)) # x is column
    ny1 = int(coords[1] * (h_orig / 1024.0))
    variants.append(("Simple Scale", (nx1, ny1)))
    
    # 2. Mirror X (If Right breast is flipped)
    # x' = 1024 - x
    nx2 = int((1024 - coords[0]) * (w_orig / 1024.0))
    ny2 = int(coords[1] * (h_orig / 1024.0))
    variants.append(("Mirror X", (nx2, ny2)))
    
    # 3. Mirror Y (If Y is bottom-up)
    # y' = 1024 - y
    nx3 = int(coords[0] * (w_orig / 1024.0))
    ny3 = int((1024 - coords[1]) * (h_orig / 1024.0))
    variants.append(("Mirror Y", (nx3, ny3)))
    
    plt.figure(figsize=(15, 5))
    
    img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    
    for i, (name, (cx, cy)) in enumerate(variants):
        disp_img = img_color.copy()
        r_scaled = int(radius * scale_y)
        cv2.circle(disp_img, (cx, cy), r_scaled, (0, 0, 255), 10) # Thick red circle
        
        plt.subplot(1, 3, i+1)
        plt.imshow(cv2.cvtColor(disp_img, cv2.COLOR_BGR2RGB))
        plt.title(f"{name}\n({cx}, {cy})")
        plt.axis('off')
    
    plt.savefig('debug_mask_check_v2.png')
    print("Saved debug_mask_check_v2.png")

if __name__ == "__main__":
    debug_mask_alignment()
