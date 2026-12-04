"""Capture aligned RGB and depth frames from an Intel RealSense camera."""

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs


def build_depth_visual(depth_meters, alpha=0.03):
    """Build a color visualization from a depth image in meters."""
    max_depth = np.nanmax(depth_meters)
    scale = alpha if max_depth <= 0 else 255.0 / max_depth
    depth_visual = cv2.convertScaleAbs(depth_meters, alpha=scale)
    return cv2.applyColorMap(depth_visual, cv2.COLORMAP_JET)


def capture_rgb_and_depth(width=1280, height=720, fps=30, debug=False):
    """
    Capture one aligned RGB and depth frame.

    Args:
        width (int): Stream width.
        height (int): Stream height.
        fps (int): Stream frame rate.
        debug (bool): When True, show RGB and depth visualization windows.

    Returns:
        tuple[np.ndarray, np.ndarray]: RGB/BGR image and depth image in meters.
    """
    pipeline = rs.pipeline()
    config = rs.config()

    config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)

    try:
        profile = pipeline.start(config)
        depth_sensor = profile.get_device().first_depth_sensor()
        depth_scale = depth_sensor.get_depth_scale()
        align = rs.align(rs.stream.color)

        while True:
            frames = pipeline.wait_for_frames()
            aligned_frames = align.process(frames)

            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()

            if not depth_frame or not color_frame:
                continue

            color_image = np.asanyarray(color_frame.get_data())
            depth_raw = np.asanyarray(depth_frame.get_data())
            depth_meters = depth_raw.astype(np.float32) * depth_scale

            if debug:
                depth_visual = build_depth_visual(depth_meters)
                cv2.imshow("Debug: RGB", color_image)
                cv2.imshow("Debug: Depth", depth_visual)
                cv2.waitKey(1)

            return color_image, depth_meters
    finally:
        pipeline.stop()
        if debug:
            cv2.destroyAllWindows()


def get_color_camera_intrinsics(width=1280, height=720, fps=30):
    """
    Read the RealSense color camera intrinsics.

    Returns:
        tuple[np.ndarray, np.ndarray]: Camera matrix K and distortion coefficients.
    """
    pipeline = rs.pipeline()
    config = rs.config()

    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)

    try:
        profile = pipeline.start(config)
        color_stream = profile.get_stream(rs.stream.color)
        intrinsics = color_stream.as_video_stream_profile().get_intrinsics()

        camera_matrix = np.array(
            [
                [intrinsics.fx, 0, intrinsics.ppx],
                [0, intrinsics.fy, intrinsics.ppy],
                [0, 0, 1],
            ],
            dtype=float,
        )
        distortion_coeffs = np.array(intrinsics.coeffs, dtype=float)

        return camera_matrix, distortion_coeffs
    finally:
        pipeline.stop()


def save_rgb_and_depth(color_image, depth_meters, output_dir):
    """Save RGB image, depth in meters, and a color depth visualization."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    rgb_path = output_path / f"rgb_{timestamp}.png"
    depth_npy_path = output_path / f"depth_meters_{timestamp}.npy"
    depth_visual_path = output_path / f"depth_visual_{timestamp}.png"

    cv2.imwrite(str(rgb_path), color_image)
    np.save(str(depth_npy_path), depth_meters)
    cv2.imwrite(str(depth_visual_path), build_depth_visual(depth_meters))

    return {
        "rgb": rgb_path,
        "depth_meters": depth_npy_path,
        "depth_visual": depth_visual_path,
    }
