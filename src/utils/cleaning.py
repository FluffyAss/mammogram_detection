import cv2
import numpy as np

def clean_breast_mask(img, mask=None):
    """
    Applies confirmed preprocessing to remove artifacts and background:
    1. Thresholding + Morphological Operations to separate breast from artifacts.
    2. Uses 'Erode -> Select Largest -> Dilate' strategy to break thin connections.
    3. Smooths edges and crops to ROI.
    
    Args:
        img (np.ndarray): Input image (BGR or Gray).
        mask (np.ndarray, optional): ROI mask to be cropped identically.
        
    Returns:
        np.ndarray: Cleaned and cropped image.
        (np.ndarray): Cropped mask (only if input mask is provided).
        Returns None (or None, None) if cleaning fails.
    """
    if img is None: 
        return (None, None) if mask is not None else None
    
    # Handle Grayscale inputs
    if len(img.shape) == 3 and img.shape[2] == 1:
        img = img[:, :, 0]

    if len(img.shape) == 2:
        gray = img
        is_gray = True
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        is_gray = False
    
    # 2. Hard Thresholding
    # Keep low enough to include dense tissue, high enough to exclude dark noise
    _, thresh = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
    
    # 3. Aggressive Erosion to break connections (labels vs breast)
    # Using a 5x5 kernel with 2 iterations = roughly 10px gap required
    kernel = np.ones((5, 5), np.uint8)
    eroded = cv2.erode(thresh, kernel, iterations=3)
    
    # 4. Find Contours on ERODED mask
    contours, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        # Fallback: try original thresh if erosion killed everything
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return (img, mask) if mask is not None else img
        
    # 5. Filter Contours by Area and Position to exclude edge text
    valid_contours = []
    h_img, w_img = gray.shape
    min_area = (h_img * w_img) * 0.05 # At least 5% of the image
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > min_area:
            valid_contours.append(cnt)
            
    if not valid_contours:
        # Fallback if too strict
        valid_contours = sorted(contours, key=cv2.contourArea, reverse=True)[:1]
    else:
        # Keep the largest valid one
        valid_contours = sorted(valid_contours, key=cv2.contourArea, reverse=True)[:1]
        
    largest_core = valid_contours[0]
    
    # 6. Create Base Mask from Core
    core_mask = np.zeros_like(gray)
    cv2.drawContours(core_mask, [largest_core], -1, 255, -1)
    
    # Extra Step: Clear the absolute edges to guarantee no text sneaks in
    edge_margin = int(min(h_img, w_img) * 0.02) # 2% margin
    core_mask[0:edge_margin, :] = 0  # Top
    core_mask[-edge_margin:, :] = 0 # Bottom
    # We don't clear left/right aggressively because the breast touches one side
    
    # 7. Dilate back to recover tissue boundary (compensate for erosion)
    # We erode 3 times, so dilate 5 times
    dilated_mask = cv2.dilate(core_mask, kernel, iterations=5)
    
    # 8. Soften Edges (Gaussian Blur)
    soft_mask = cv2.GaussianBlur(dilated_mask, (45, 45), 0)
    
    # Normalize mask
    mask_float = soft_mask.astype(np.float32) / 255.0
    
    # 9. Apply Mask
    if is_gray:
        cleaned_float = gray.astype(np.float32) * mask_float
    else:
        cleaned_float = img.astype(np.float32) * mask_float[..., np.newaxis]
        
    cleaned = cleaned_float.astype(np.uint8)
    
    # 10. Crop to Bounding Box of the DILATED mask
    x, y, w, h = cv2.boundingRect(dilated_mask)
    pad = 30
    h_img, w_img = list(gray.shape)
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(w_img, x + w + pad)
    y2 = min(h_img, y + h + pad)
    
    cropped_img = cleaned[y1:y2, x1:x2]
    
    if mask is not None:
        cropped_mask = mask[y1:y2, x1:x2]
        return cropped_img, cropped_mask
    
    return cropped_img
