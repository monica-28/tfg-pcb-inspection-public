"""Read Intel RealSense color camera intrinsics."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyrealsense2 as rs


def get_color_camera_intrinsics(width=1280, height=720, fps=30):
    """Start the RealSense pipeline and return the color camera intrinsics."""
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

        return camera_matrix, distortion_coeffs, intrinsics
    finally:
        pipeline.stop()


def save_intrinsics(output_path, camera_matrix, distortion_coeffs):
    """Save camera intrinsics as JSON or NPZ depending on the output extension."""
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    if output_file.suffix.lower() == ".npz":
        np.savez(output_file, camera_matrix=camera_matrix, distortion_coeffs=distortion_coeffs)
        return

    data = {
        "camera_matrix": camera_matrix.tolist(),
        "distortion_coeffs": distortion_coeffs.tolist(),
    }
    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def build_parser():
    """Build the command line interface."""
    parser = argparse.ArgumentParser(description="Read Intel RealSense color camera intrinsics.")
    parser.add_argument("--width", type=int, default=1280, help="Color stream width.")
    parser.add_argument("--height", type=int, default=720, help="Color stream height.")
    parser.add_argument("--fps", type=int, default=30, help="Color stream FPS.")
    parser.add_argument("--output", help="Optional output path. Use .json or .npz.")
    return parser


def main():
    args = build_parser().parse_args()

    camera_matrix, distortion_coeffs, _intrinsics = get_color_camera_intrinsics(
        width=args.width,
        height=args.height,
        fps=args.fps,
    )

    print("Intrinsic matrix K:")
    print(camera_matrix)

    print("Distortion coefficients:")
    print(distortion_coeffs)

    if args.output:
        save_intrinsics(args.output, camera_matrix, distortion_coeffs)
        print(f"Camera intrinsics saved to: {args.output}")


if __name__ == "__main__":
    main()
