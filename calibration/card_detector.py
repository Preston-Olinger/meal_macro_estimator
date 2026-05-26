import cv2
import numpy as np


def detect_card(card_image_path: str) -> dict:
    """
    Detect calibration card features and compute px/cm scale + homography.
    Returns dict with px_per_cm, homography_matrix, crosshair_centers, confidence.
    """
    img = cv2.imread(card_image_path)
    if img is None:
        raise ValueError(f"Could not load image: {card_image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    crosshairs = _detect_crosshairs(gray)

    if crosshairs is not None and len(crosshairs) == 4:
        crosshairs = _sort_corners(crosshairs)
        px_per_cm = _compute_px_per_cm_from_crosshairs(crosshairs)
        homography = _compute_homography(crosshairs)
        confidence = "high"
        return {
            "px_per_cm": px_per_cm,
            "homography_matrix": homography,
            "crosshair_centers": crosshairs,
            "confidence": confidence,
        }

    bar_result = _detect_reference_bar(gray)
    if bar_result is not None:
        px_per_cm, fake_corners = bar_result
        homography = np.eye(3, dtype=np.float64)
        return {
            "px_per_cm": px_per_cm,
            "homography_matrix": homography,
            "crosshair_centers": fake_corners,
            "confidence": "medium",
        }

    checkerboard_result = _detect_checkerboard(gray)
    if checkerboard_result is not None:
        px_per_cm = checkerboard_result
        homography = np.eye(3, dtype=np.float64)
        return {
            "px_per_cm": px_per_cm,
            "homography_matrix": homography,
            "crosshair_centers": [],
            "confidence": "low",
        }

    # Final fallback: assume card fills image and use image width as 85.6mm
    px_per_cm = w / 8.56
    return {
        "px_per_cm": px_per_cm,
        "homography_matrix": np.eye(3, dtype=np.float64),
        "crosshair_centers": [],
        "confidence": "low",
    }


def _detect_crosshairs(gray: np.ndarray):
    """
    Detect 4 crosshair targets. Primary: HoughCircles. Fallback: contour analysis.
    Crosshairs are black lines on white inside a circle inside a square.
    """
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=gray.shape[0] // 6,
        param1=80,
        param2=30,
        minRadius=10,
        maxRadius=min(gray.shape) // 6,
    )

    centers = []
    if circles is not None:
        circles = np.round(circles[0]).astype(int)
        for (cx, cy, r) in circles:
            roi = gray[max(0, cy - r):cy + r, max(0, cx - r):cx + r]
            if roi.size == 0:
                continue
            refined = _refine_crosshair_center(roi, cx - r, cy - r)
            centers.append(refined)
            if len(centers) == 4:
                break

    if len(centers) == 4:
        return centers

    # Contour-based fallback
    centers = _detect_crosshairs_contours(gray)
    return centers if len(centers) == 4 else None


def _refine_crosshair_center(roi: np.ndarray, offset_x: int, offset_y: int):
    """Find crosshair intersection by detecting the two lines inside the ROI."""
    if roi.size == 0:
        return (offset_x + roi.shape[1] // 2, offset_y + roi.shape[0] // 2)

    _, thresh = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    lines = cv2.HoughLinesP(thresh, 1, np.pi / 180, threshold=10, minLineLength=roi.shape[0] // 4, maxLineGap=5)

    if lines is None or len(lines) < 2:
        cx = offset_x + roi.shape[1] // 2
        cy = offset_y + roi.shape[0] // 2
        return (cx, cy)

    # Use centroid of dark pixels as approximation of intersection
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) == 0:
        return (offset_x + roi.shape[1] // 2, offset_y + roi.shape[0] // 2)

    cy_local = int(np.mean(coords[:, 0]))
    cx_local = int(np.mean(coords[:, 1]))
    return (offset_x + cx_local, offset_y + cy_local)


def _detect_crosshairs_contours(gray: np.ndarray):
    """Fallback: find square contours containing a circle containing lines."""
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    img_area = gray.shape[0] * gray.shape[1]

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < img_area * 0.001 or area > img_area * 0.05:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        if len(approx) == 4:
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = bw / bh if bh > 0 else 0
            if 0.7 < aspect < 1.3:
                cx = x + bw // 2
                cy = y + bh // 2
                candidates.append((cx, cy, area))

    candidates.sort(key=lambda c: c[2], reverse=True)
    centers = [(c[0], c[1]) for c in candidates[:4]]
    return centers


def _sort_corners(centers):
    """Sort 4 points into [top-left, top-right, bottom-right, bottom-left] order."""
    pts = np.array(centers, dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return [tuple(tl.astype(int)), tuple(tr.astype(int)),
            tuple(br.astype(int)), tuple(bl.astype(int))]


def _compute_px_per_cm_from_crosshairs(corners):
    """
    Compute px/cm using the known 50mm horizontal spacing between crosshairs.
    corners = [TL, TR, BR, BL]
    """
    tl, tr, br, bl = [np.array(c) for c in corners]
    top_dist = np.linalg.norm(tr - tl)
    bottom_dist = np.linalg.norm(br - bl)
    avg_horizontal_px = (top_dist + bottom_dist) / 2.0
    # Known horizontal spacing = 50mm = 5cm
    px_per_cm = avg_horizontal_px / 5.0
    return float(px_per_cm)


def _compute_homography(corners):
    """
    Compute homography mapping crosshair corners to their known real-world
    positions. Card crosshairs span 50mm wide x 20mm tall.
    """
    tl, tr, br, bl = corners
    src = np.array([tl, tr, br, bl], dtype=np.float32)

    # Destination: rectified card with 50mm x 20mm crosshair spacing
    # Scale to pixels using estimated px/mm from src
    top_width = np.linalg.norm(np.array(tr) - np.array(tl))
    scale = top_width / 50.0  # px per mm
    dst_w = 50.0 * scale
    dst_h = 20.0 * scale

    dst = np.array([
        [0, 0],
        [dst_w, 0],
        [dst_w, dst_h],
        [0, dst_h],
    ], dtype=np.float32)

    H, _ = cv2.findHomography(src, dst)
    return H


def _detect_reference_bar(gray: np.ndarray):
    """
    Fallback: detect the 8cm reference bar printed on the card.
    Returns (px_per_cm, fake_corners) or None.
    """
    # Look for a long horizontal dark line in the upper portion of the image
    upper = gray[:gray.shape[0] // 2, :]
    blurred = cv2.GaussianBlur(upper, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=50,
                             minLineLength=upper.shape[1] // 4, maxLineGap=10)

    if lines is None:
        return None

    # Find the longest roughly-horizontal line
    best = None
    best_len = 0
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if angle < 10 or angle > 170:
            length = np.linalg.norm([x2 - x1, y2 - y1])
            if length > best_len:
                best_len = length
                best = (x1, y1, x2, y2)

    if best is None or best_len < 50:
        return None

    px_per_cm = best_len / 8.0  # bar is 8cm
    x1, y1, x2, y2 = best
    fake_corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    return px_per_cm, fake_corners


def _detect_checkerboard(gray: np.ndarray):
    """
    Fallback: detect checkerboard strip along top edge for scale estimation.
    Returns px_per_cm or None.
    """
    top_strip = gray[:gray.shape[0] // 5, :]
    _, thresh = cv2.threshold(top_strip, 128, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    squares = []
    for cnt in contours:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        if len(approx) == 4:
            x, y, bw, bh = cv2.boundingRect(cnt)
            if 0.7 < bw / bh < 1.3 and bw > 5:
                squares.append(bw)

    if len(squares) < 4:
        return None

    avg_square_px = np.median(squares)
    # Checkerboard squares are typically ~5mm each
    px_per_cm = avg_square_px / 0.5
    return float(px_per_cm)
