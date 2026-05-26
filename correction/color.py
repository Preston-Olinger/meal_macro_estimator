import cv2
import numpy as np


# Expected hue ranges (degrees, 0-180 in OpenCV HSV) for color patches
_EXPECTED_PATCHES = {
    "red":    (0, 10),
    "yellow": (25, 35),
    "green":  (55, 75),
    "blue":   (100, 130),
}


def normalize_color(image: np.ndarray, card_image_path: str) -> tuple[np.ndarray, list[str]]:
    """
    Apply white balance correction to a meal image using the calibration card.
    Returns (corrected_image_rgb, warnings).
    """
    warnings = []

    card_bgr = cv2.imread(card_image_path)
    if card_bgr is None:
        warnings.append(f"Color correction: could not load card image '{card_image_path}' — skipping")
        return image, warnings

    card_rgb = cv2.cvtColor(card_bgr, cv2.COLOR_BGR2RGB)
    ch, cw = card_rgb.shape[:2]

    gray_patch = _sample_region(card_rgb, 0, 0, cw // 3, ch // 2)
    white_patch = _sample_region(card_rgb, cw // 2, 0, cw, ch // 3)

    gray_mean = np.mean(gray_patch.reshape(-1, 3), axis=0).astype(np.float32)
    white_mean = np.mean(white_patch.reshape(-1, 3), axis=0).astype(np.float32)

    target_gray = np.array([128.0, 128.0, 128.0])
    target_white = np.array([255.0, 255.0, 255.0])

    gain_gray = np.where(gray_mean > 0, target_gray / gray_mean, 1.0)
    gain_white = np.where(white_mean > 0, target_white / white_mean, 1.0)
    gain = (gain_gray + gain_white) / 2.0

    corrected = np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8)

    patch_warnings = _validate_color_patches(card_rgb, gain, cw, ch)
    warnings.extend(patch_warnings)

    return corrected, warnings


def _sample_region(img: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    """Extract a region from an image, clamped to image bounds."""
    h, w = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    return img[y1:y2, x1:x2]


def _validate_color_patches(card_rgb: np.ndarray, gain: np.ndarray, cw: int, ch: int) -> list[str]:
    """
    Sample the bottom row color patches (red, yellow, green, blue) and verify
    corrected hues are reasonable. Returns warning strings for any failures.
    """
    warnings = []
    patch_names = ["red", "yellow", "green", "blue"]
    patch_width = cw // 4

    for i, name in enumerate(patch_names):
        x1 = i * patch_width
        x2 = x1 + patch_width
        patch = _sample_region(card_rgb, x1, ch - ch // 4, x2, ch)
        if patch.size == 0:
            continue

        corrected_patch = np.clip(patch.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        patch_hsv = cv2.cvtColor(corrected_patch, cv2.COLOR_RGB2HSV)
        mean_hue = float(np.mean(patch_hsv[:, :, 0]))

        lo, hi = _EXPECTED_PATCHES[name]
        if name == "red":
            in_range = mean_hue <= hi or mean_hue >= 170
        else:
            in_range = lo <= mean_hue <= hi

        if not in_range:
            warnings.append(
                f"Color patch '{name}' hue after correction ({mean_hue:.1f}°) "
                f"outside expected range [{lo}°–{hi}°] — color calibration may be off"
            )

    return warnings
