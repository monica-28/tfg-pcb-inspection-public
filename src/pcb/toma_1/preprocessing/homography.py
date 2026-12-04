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
