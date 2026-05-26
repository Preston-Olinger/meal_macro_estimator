import cv2
import numpy as np


def correct_geometry(image_path: str, homography_matrix: np.ndarray) -> np.ndarray:
    """
    Load image, apply perspective warp using homography, return RGB numpy array.
    """
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise ValueError(f"Could not load image: {image_path}")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    h, w = img_rgb.shape[:2]
    corrected = cv2.warpPerspective(img_rgb, homography_matrix, (w, h))
    return corrected
