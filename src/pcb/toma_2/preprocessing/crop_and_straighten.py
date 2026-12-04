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


def warp_numeric_map_affine(z_map, rotation_matrix, output_size, invalid_zero=True):
    """
    Apply an affine transform to a numeric depth/height map.

    The map is warped through value/weight interpolation so invalid pixels do
    not dilute valid depth values during rotation.
    """
    z = z_map.astype(np.float32)

    valid = np.isfinite(z)
    if invalid_zero:
        valid = valid & (z > 0)

    z_filled = np.where(valid, z, 0).astype(np.float32)
    valid_weights = valid.astype(np.float32)

    warped_values = cv2.warpAffine(
        z_filled,
        rotation_matrix,
        output_size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    warped_weights = cv2.warpAffine(
        valid_weights,
        rotation_matrix,
        output_size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    warped_z = np.full(warped_values.shape, np.nan, dtype=np.float32)
    valid_output = warped_weights > 1e-6
    warped_z[valid_output] = warped_values[valid_output] / warped_weights[valid_output]

    return warped_z


def crop_and_straighten_pcb(img_bgr, z_map=None, debug=False, verbose=False, max_rotation=15):
    """
    Detect the board contour, correct its rotation, and return the cropped PCB.

    When z_map is provided, the exact same rotation and crop are applied to the
    depth/height map.

    Args:
        img_bgr (numpy.ndarray): Input image in BGR format.
        z_map (numpy.ndarray | None): Optional depth/height map aligned with the RGB image.
        debug (bool): When True, show intermediate images.
        verbose (bool): When True, print debug progress messages.
        max_rotation (float): Maximum accepted corrected rotation in degrees.

    Returns:
        numpy.ndarray | None: Cropped image when z_map is not provided.
        tuple[numpy.ndarray | None, numpy.ndarray | None]: Cropped image and z_map when z_map is provided.
    """
    if img_bgr is None:
        print("Error: Input image is None.")
        return (None, None) if z_map is not None else None

    has_z_map = z_map is not None
    if has_z_map and img_bgr.shape[:2] != z_map.shape[:2]:
        raise ValueError(
            "Image and z_map must have the same dimensions: "
            f"image={img_bgr.shape[:2]}, z_map={z_map.shape[:2]}"
        )

    if verbose:
        if has_z_map:
            print("\n--- Starting PCB image + z_map processing pipeline ---")
        else:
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
        return (None, None) if has_z_map else None

    min_area_rect = cv2.minAreaRect(contour)
    (center_x, center_y), (width, height), raw_angle = min_area_rect

    angle = raw_angle
    if angle < -45:
        angle += 90
    elif angle > 45:
        angle -= 90

    if abs(angle) > max_rotation:
        if verbose:
            print(f"Warning: corrected angle {angle:.2f} degrees is too large. Rotation ignored.")
        angle = 0

    if verbose:
        print(f"Raw angle: {raw_angle:.2f} degrees | Corrected angle: {angle:.2f} degrees")

    rotation_matrix = cv2.getRotationMatrix2D((center_x, center_y), angle, 1.0)
    image_h, image_w = img_bgr.shape[:2]
    output_size = (image_w, image_h)
    straightened_image = cv2.warpAffine(
        img_bgr,
        rotation_matrix,
        output_size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    straightened_z = None
    if has_z_map:
        straightened_z = warp_numeric_map_affine(
            z_map,
            rotation_matrix,
            output_size=output_size,
            invalid_zero=True,
        )

    crop_width = max(width, height)
    crop_height = min(width, height)

    x_crop = max(0, int(center_x - crop_width / 2))
    y_crop = max(0, int(center_y - crop_height / 2))
    x_end = min(image_w, x_crop + int(crop_width))
    y_end = min(image_h, y_crop + int(crop_height))

    cropped_pcb = straightened_image[y_crop:y_end, x_crop:x_end]
    cropped_z = straightened_z[y_crop:y_end, x_crop:x_end] if has_z_map else None

    if cropped_pcb.size == 0 or (has_z_map and cropped_z.size == 0):
        print("Error: Cropped PCB image is empty.")
        return (None, None) if has_z_map else None

    if debug:
        show(cropped_pcb, "Debug: Straightened and Cropped PCB")
        if has_z_map:
            show(cropped_z, "Debug: Straightened and Cropped z_map", cmap="viridis")

    if verbose:
        if has_z_map:
            print("--- PCB image + z_map processing pipeline finished ---")
        else:
            print("--- PCB image processing pipeline finished ---")

    if has_z_map:
        return cropped_pcb, cropped_z

    return cropped_pcb
