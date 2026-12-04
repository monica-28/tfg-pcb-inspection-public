"""PCB image preprocessing: detection, straightening, and cropping."""

import cv2
import numpy as np

from common.visualization import show


def detect_black_board_contour(img_bgr, debug=False):
    """Detect the main contour of a black PCB in a BGR image."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    _, threshold = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = np.ones((7, 7), np.uint8)
    threshold = cv2.morphologyEx(threshold, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        raise ValueError("No contours were found.")

    contour = max(contours, key=cv2.contourArea)

    if debug:
        debug_img = img_bgr.copy()
        cv2.drawContours(debug_img, [contour], -1, (0, 255, 0), 3)
        show(debug_img, "Debug: main PCB contour")

    return contour


def crop_and_straighten_pcb(img_bgr, debug=False, verbose=False):
    """
    Detect the board contour, correct its rotation, and return the cropped PCB.

    Args:
        img_bgr (numpy.ndarray): Input image in BGR format.
        debug (bool): When True, show intermediate images.
        verbose (bool): When True, print debug progress messages.

    Returns:
        numpy.ndarray | None: Straightened and cropped image, or None on failure.
    """
    if img_bgr is None:
        print("Error: Input image is None.")
        return None

    if verbose:
        print("\n--- Starting PCB image processing pipeline ---")

    try:
        contour = detect_black_board_contour(img_bgr)
        if debug:
            img_with_contour_debug = img_bgr.copy()
            cv2.drawContours(img_with_contour_debug, [contour], -1, (0, 255, 0), 3)
            box = cv2.boxPoints(cv2.minAreaRect(contour))
            box = np.intp(box)
            cv2.drawContours(img_with_contour_debug, [box], 0, (0, 0, 255), 3)
            show(img_with_contour_debug, "Debug: Detected PCB Contour and MinAreaRect")
    except ValueError as exc:
        print(f"Error detecting PCB contour: {exc}")
        return None

    min_area_rect = cv2.minAreaRect(contour)
    (center_x, center_y), (width, height), angle = min_area_rect

    rotation_matrix = cv2.getRotationMatrix2D((center_x, center_y), angle, 1.0)
    straightened_image = cv2.warpAffine(img_bgr, rotation_matrix, (img_bgr.shape[1], img_bgr.shape[0]))

    x_crop = max(0, int(center_x - width / 2))
    y_crop = max(0, int(center_y - height / 2))
    cropped_pcb = straightened_image[y_crop:y_crop + int(height), x_crop:x_crop + int(width)]

    if cropped_pcb.size == 0:
        print("Error: Cropped PCB image is empty.")
        return None

    if debug:
        show(cropped_pcb, "Debug: Straightened and Cropped PCB")

    if verbose:
        print("--- PCB image processing pipeline finished ---")
    return cropped_pcb
