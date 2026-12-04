"""Compute and apply homographies to align PCB images."""

import cv2
import numpy as np


def compute_homography(src_points, dst_points):
    """Compute the homography matrix from four source points and four destination points."""
    if len(src_points) != 4 or len(dst_points) != 4:
        raise ValueError("Exactly 4 source points and 4 destination points are required.")

    if any(point is None for point in src_points):
        raise ValueError("Detected points contain null values. Homography cannot be computed.")

    src = np.array(src_points, dtype=np.float32)
    dst = np.array(dst_points, dtype=np.float32)

    return cv2.getPerspectiveTransform(src, dst)


def apply_homography(image, homography_matrix, base_image):
    """Apply the homography using the base image size as the output size."""
    h_base, w_base = base_image.shape[:2]
    return cv2.warpPerspective(image, homography_matrix, (w_base, h_base))


def warp_numeric_map_perspective(z_map, homography_matrix, output_size, invalid_zero=True):
    """
    Apply a perspective transform to a numeric depth/height map.

    The map is warped through value/weight interpolation so invalid pixels do
    not dilute valid depth values during homography.
    """
    z = z_map.astype(np.float32)

    valid = np.isfinite(z)
    if invalid_zero:
        valid = valid & (z > 0)

    z_filled = np.where(valid, z, 0).astype(np.float32)
    valid_weights = valid.astype(np.float32)

    warped_values = cv2.warpPerspective(
        z_filled,
        homography_matrix,
        output_size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    warped_weights = cv2.warpPerspective(
        valid_weights,
        homography_matrix,
        output_size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    warped_z = np.full(warped_values.shape, np.nan, dtype=np.float32)
    valid_output = warped_weights > 1e-6
    warped_z[valid_output] = warped_values[valid_output] / warped_weights[valid_output]

    return warped_z


def apply_homography_to_image_and_zmap(image, z_map, homography_matrix, base_image):
    """Apply the same homography to an RGB image and its aligned depth/height map."""
    h_base, w_base = base_image.shape[:2]
    output_size = (w_base, h_base)

    warped_image = cv2.warpPerspective(
        image,
        homography_matrix,
        output_size,
        flags=cv2.INTER_LINEAR,
    )
    warped_z = warp_numeric_map_perspective(
        z_map,
        homography_matrix,
        output_size=output_size,
        invalid_zero=True,
    )

    return warped_image, warped_z
