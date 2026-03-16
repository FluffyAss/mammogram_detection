import cv2
import numpy as np

def remove_artifacts(image):
    """
    Removes background and artifacts by extracting the largest connected component (the breast).
    Also crops the image to the bounding box of the breast.
    
    Args:
        image: Grayscale numpy array (H, W).
    
    Returns:
        processed_image: Image with background/artifacts removed and cropped.
        bbox: (x, y, w, h) of the crop, to adjust mask coordinates if needed.
    """
    # 1. Binarize (Otsu) to separate foreground objects
    # Ensure uint8
    if image.dtype != np.uint8:
        image = (image / 256).astype(np.uint8) if image.max() > 255 else image.astype(np.uint8)
        
    _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 2. Find Contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return image, (0, 0, image.shape[1], image.shape[0])

    # 3. Find Largest Contour (The Breast)
    largest_contour = max(contours, key=cv2.contourArea)
    
    # 4. Create Mask for Breast
    mask = np.zeros_like(image)
    cv2.drawContours(mask, [largest_contour], -1, 255, -1)
    
    # 5. Apply Mask (Bitwise AND)
    # This removes all pixels outside the breast (labels, noise)
    processed_image = cv2.bitwise_and(image, image, mask=mask)
    
    # 6. Crop to Bounding Box
    x, y, w, h = cv2.boundingRect(largest_contour)
    # Add small padding if possible
    pad = 10
    h_img, w_img = image.shape
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(w_img, x + w + pad)
    y2 = min(h_img, y + h + pad)
    
    cropped_image = processed_image[y1:y2, x1:x2]
    
    return cropped_image, (x1, y1, x2-x1, y2-y1)
