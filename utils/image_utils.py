import cv2
import numpy as np


def order_points_clockwise(pts):
    # pts: Nx2
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def four_point_transform(image, pts, w=625, h=800):
    pts = np.array(pts, dtype="float32")
    rect = order_points_clockwise(pts)
    
    # Calculate width and height of the source quad
    # Distance between top-left and top-right (width of card in source)
    widthA = np.linalg.norm(rect[0] - rect[1])
    # Distance between top-left and bottom-left (height of card in source)
    heightA = np.linalg.norm(rect[0] - rect[3])
    
    # If source quad is landscape (wider than tall), swap destination dimensions
    # to ensure card is always warped to portrait orientation
    if widthA > heightA:
        # Card is detected sideways - swap w and h to make it portrait
        dst = np.array([[0, 0], [h - 1, 0], [h - 1, w - 1], [0, w - 1]], dtype="float32")
        M = cv2.getPerspectiveTransform(rect, dst)
        warped = cv2.warpPerspective(image, M, (h, w))
    else:
        # Card is already portrait orientation
        dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
        M = cv2.getPerspectiveTransform(rect, dst)
        warped = cv2.warpPerspective(image, M, (w, h))
    
    return warped


def correct_card_orientation(image, edge_ratio_thresh=1.2):
    """Ensure the card image is portrait and upright.

    Pokemon cards have a 3:4 aspect ratio (portrait) with:
      - Pokemon name in the top-left region
      - HP value in the top-right region
    
    This function:
      1. Ensures portrait orientation (height > width, 3:4 ratio)
      2. Uses OCR to detect text in top-left and top-right regions
      3. Picks the rotation with maximum text detection in correct positions
    """
    if image is None or image.size == 0:
        return image

    try:
        import pytesseract
        has_ocr = True
    except ImportError:
        has_ocr = False

    def score_rotation(img_candidate):
        """Score a rotation based on aspect ratio and text detection."""
        h, w = img_candidate.shape[:2]
        
        # Penalty for landscape (Pokemon cards are portrait)
        if w > h:
            aspect_penalty = 0.3
        else:
            # Reward correct 3:4 aspect ratio (width/height should be ~0.75)
            ratio = w / h
            ideal_ratio = 3.0 / 4.0
            aspect_penalty = 1.0 - min(1.0, abs(ratio - ideal_ratio) * 2.0)
        
        score = aspect_penalty
        
        # OCR-based text detection for top regions
        if has_ocr:
            try:
                # Top-left region (Pokemon name area - ~30% height, left 60% width)
                top_h = max(1, int(h * 0.30))
                left_w = max(1, int(w * 0.60))
                top_left = img_candidate[0:top_h, 0:left_w]
                
                # Top-right region (HP area - ~20% height, right 40% width)
                top_h_hp = max(1, int(h * 0.20))
                right_start = max(0, int(w * 0.60))
                top_right = img_candidate[0:top_h_hp, right_start:w]
                
                # Detect text using OCR
                config = '--psm 6'  # Assume uniform block of text
                tl_text = pytesseract.image_to_string(top_left, config=config).strip()
                tr_text = pytesseract.image_to_string(top_right, config=config).strip()
                
                # Score based on text detection
                text_score = 0.0
                if len(tl_text) > 0:  # Text in top-left (Pokemon name)
                    text_score += 1.5
                if len(tr_text) > 0:  # Text in top-right (HP)
                    text_score += 1.0
                    # Bonus if it looks like HP (contains digits)
                    if any(c.isdigit() for c in tr_text):
                        text_score += 0.5
                
                score += text_score
            except Exception:
                pass
        else:
            # Fallback to edge-based heuristic when OCR unavailable
            try:
                gray = cv2.cvtColor(img_candidate, cv2.COLOR_BGR2GRAY)
            except Exception:
                gray = img_candidate if len(img_candidate.shape) == 2 else img_candidate
            
            # Top region should have less horizontal gradient than bottom (attack text)
            strip_h = max(1, int(h * 0.20))
            sobel_y = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
            top_grad = float(sobel_y[0:strip_h, :].sum())
            bottom_grad = float(sobel_y[h - strip_h:h, :].sum())
            
            # Bottom should have more horizontal text lines
            if bottom_grad > top_grad * 1.2:
                score += 0.5
        
        return score

    # Generate 4 rotation candidates
    rotations = [
        image,  # 0 degrees
        cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE),  # 90 degrees
        cv2.rotate(image, cv2.ROTATE_180),  # 180 degrees
        cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)  # 270 degrees
    ]

    best_img = image
    best_score = -1.0
    
    for cand in rotations:
        try:
            s = score_rotation(cand)
            if s > best_score:
                best_score = s
                best_img = cand
        except Exception:
            continue

    return best_img


def find_card_quads_by_contours(image_gray, min_area=10000):
    # return list of 4-point arrays (float32)
    cnts, _ = cv2.findContours(image_gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    quads = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            pts = approx.reshape(4, 2).astype('float32')
            quads.append(pts)
        else:
            # try minAreaRect
            rect = cv2.minAreaRect(c)
            box = cv2.boxPoints(rect)
            box = np.array(box, dtype="float32")
            quads.append(box)
    return quads
