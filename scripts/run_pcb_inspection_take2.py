"""CLI to run toma 2 PCB inspection with RGB, depth, and height correction."""

import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common.config import (
    DEFAULT_BASE_IMAGE_PATH,
    DEFAULT_DST_POINTS,
    DEFAULT_EXPECTED_POSITIONS_CSV,
    DEFAULT_FIDUCIAL_MODEL_PATH_2,
    DEFAULT_MODEL_PATH_2,
    DEFAULT_REALSENSE_CAMERA_MATRIX,
    DEFAULT_REALSENSE_DIST_COEFFS,
    DEFAULT_REALSENSE_INTRINSICS_SIZE,
)
from pcb.toma_2.preprocessing.pipeline import process_image
from pcb.toma_2.realsense_capture import capture_rgb_and_depth, get_color_camera_intrinsics, save_rgb_and_depth
from pcb.toma_2.validation import (
    build_error_list,
    correct_yolo_detections_with_depth,
    get_depth_correction_yolo_detections,
    plot_detected_corrected_expected,
    plot_only_errors,
    print_error_list,
    summarize_validation,
    validate_geometry,
)

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
TIMESTAMP_PATTERN = re.compile(r"(\d{8}_\d{6})")


def parse_dst_points(raw_points):
    """Convert 'x,y;x,y;x,y;x,y' into four destination points."""
    points = []
    for raw_point in raw_points.split(";"):
        x_raw, y_raw = raw_point.split(",")
        points.append((float(x_raw), float(y_raw)))

    if len(points) != 4:
        raise argparse.ArgumentTypeError("Exactly 4 points are expected: 'x,y;x,y;x,y;x,y'.")

    return points


def build_parser():
    """Build the command line interface."""
    parser = argparse.ArgumentParser(
        description="Run toma 2 PCB inspection using RealSense RGB/depth or existing RGB/depth files."
    )
    parser.add_argument(
        "--input",
        help="Existing RGB image or folder. If omitted, the RealSense camera is used.",
    )
    parser.add_argument(
        "--z-map",
        help="Existing depth map .npy or folder. Required when --input is used.",
    )
    parser.add_argument("--output-dir", help="Optional folder where processed RGB/depth outputs are saved.")
    parser.add_argument("--save-capture", action="store_true", help="Save the raw camera RGB/depth capture.")

    parser.add_argument("--camera-width", type=int, default=1280, help="RealSense color/depth stream width.")
    parser.add_argument("--camera-height", type=int, default=720, help="RealSense color/depth stream height.")
    parser.add_argument("--camera-fps", type=int, default=30, help="RealSense stream frame rate.")
    parser.add_argument("--camera-matrix", help="Optional .npy file with a 3x3 camera matrix.")
    parser.add_argument("--dist-coeffs", help="Optional .npy file with distortion coefficients.")
    parser.add_argument(
        "--intrinsics-size",
        default=f"{DEFAULT_REALSENSE_INTRINSICS_SIZE[0]},{DEFAULT_REALSENSE_INTRINSICS_SIZE[1]}",
        help="Resolution of the provided intrinsics as 'width,height'.",
    )

    parser.add_argument("--fiducial-model", default=str(DEFAULT_FIDUCIAL_MODEL_PATH_2), help="YOLO fiducial model.")
    parser.add_argument("--validation-model", default=str(DEFAULT_MODEL_PATH_2), help="YOLO component model.")
    parser.add_argument(
        "--base-image",
        default=str(DEFAULT_BASE_IMAGE_PATH),
        help="Base image used to define the homography output size.",
    )
    parser.add_argument(
        "--expected-csv",
        default=str(DEFAULT_EXPECTED_POSITIONS_CSV),
        help="CSV with expected component positions.",
    )
    parser.add_argument(
        "--dst-points",
        type=parse_dst_points,
        default=DEFAULT_DST_POINTS,
        required=True,
        help="Destination points in TL,TR,BL,BR order: 'x,y;x,y;x,y;x,y'.",
    )

    parser.add_argument("--conf", type=float, default=0.5, help="Minimum YOLO confidence for fiducial detection.")
    parser.add_argument("--roi-frac-w", type=float, default=0.1, help="ROI width fraction relative to the box.")
    parser.add_argument("--roi-frac-h", type=float, default=0.1, help="ROI height fraction relative to the box.")
    parser.add_argument("--min-area", type=float, default=2, help="Minimum blob area for fiducial detection.")
    parser.add_argument("--max-area", type=float, default=1000, help="Maximum blob area for fiducial detection.")
    parser.add_argument("--skip-preprocess", action="store_true", help="Skip crop and straightening before homography.")

    parser.add_argument("--validation-conf", type=float, default=0.35, help="YOLO confidence threshold for components.")
    parser.add_argument("--validation-imgsz", type=int, default=960, help="YOLO image size for component detection.")
    parser.add_argument("--max-dist-px", type=float, default=70, help="Maximum allowed center distance in pixels.")
    parser.add_argument("--pcb-depth-percentile", type=float, default=95, help="Percentile used for PCB plane depth.")
    parser.add_argument("--top-component-percentile", type=float, default=1, help="Percentile used for component top depth.")
    parser.add_argument("--inner-ratio", type=float, default=0.8, help="Central bbox ratio used for height estimation.")
    parser.add_argument("--max-height-m", type=float, default=0.08, help="Maximum reasonable component height in meters.")

    parser.add_argument("--show", action="store_true", help="Show debug plots and detailed tables.")
    parser.add_argument("--hide-error-plot", action="store_true", help="Hide the geometric validation error plot.")
    return parser


def parse_intrinsics_size(raw_size):
    """Parse an intrinsics size string as (width, height)."""
    width_raw, height_raw = raw_size.split(",")
    return int(width_raw), int(height_raw)


def load_yolo_model(model_path):
    """Load one YOLO model from disk."""
    from ultralytics import YOLO

    model_file = Path(model_path)
    if not model_file.exists():
        raise FileNotFoundError(f"YOLO model was not found: {model_file}")

    return YOLO(str(model_file))


def load_file_inputs(image_path, z_map_path):
    """Load an existing RGB image and depth map from disk."""
    if not z_map_path:
        raise ValueError("--z-map is required when --input is used.")

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")

    z_map = np.load(str(z_map_path)).astype(np.float32)
    return image, z_map


def extract_timestamp(path):
    """Extract a capture timestamp from a file name."""
    match = TIMESTAMP_PATTERN.search(Path(path).stem)
    if not match:
        return None

    return match.group(1)


def collect_files_by_timestamp(folder, suffixes):
    """Collect files in one folder and index them by timestamp."""
    indexed_files = {}
    for path in sorted(Path(folder).iterdir()):
        if not path.is_file() or path.suffix.lower() not in suffixes:
            continue

        timestamp = extract_timestamp(path)
        if timestamp is None:
            continue

        if timestamp in indexed_files:
            raise ValueError(f"Several files share timestamp {timestamp} in {folder}.")

        indexed_files[timestamp] = path

    return indexed_files


def collect_file_pairs(input_path, z_map_path):
    """Collect one RGB/depth pair or match every pair in two folders by timestamp."""
    image_source = Path(input_path)
    depth_source = Path(z_map_path) if z_map_path else None

    if depth_source is None:
        raise ValueError("--z-map is required when --input is used.")

    if image_source.is_file() and depth_source.is_file():
        return [(image_source, depth_source)]

    if image_source.is_dir() and depth_source.is_dir():
        image_files = collect_files_by_timestamp(image_source, IMAGE_EXTENSIONS)
        depth_files = collect_files_by_timestamp(depth_source, {".npy"})

        common_timestamps = sorted(set(image_files) & set(depth_files))
        if not common_timestamps:
            raise ValueError(f"No RGB/depth pairs found by timestamp in {image_source} and {depth_source}.")

        missing_depth = sorted(set(image_files) - set(depth_files))
        missing_rgb = sorted(set(depth_files) - set(image_files))
        if missing_depth:
            print(f"[WARN] RGB files without matching depth timestamp: {missing_depth}")
        if missing_rgb:
            print(f"[WARN] Depth files without matching RGB timestamp: {missing_rgb}")

        return [(image_files[timestamp], depth_files[timestamp]) for timestamp in common_timestamps]

    raise ValueError("--input and --z-map must both be files or both be folders.")


def load_intrinsics(args):
    """Load intrinsics from files, camera, or project defaults."""
    original_size = parse_intrinsics_size(args.intrinsics_size)

    if args.camera_matrix:
        camera_matrix = np.load(args.camera_matrix).astype(np.float64)
    elif args.input:
        camera_matrix = DEFAULT_REALSENSE_CAMERA_MATRIX.copy()
    else:
        camera_matrix, _ = get_color_camera_intrinsics(
            width=args.camera_width,
            height=args.camera_height,
            fps=args.camera_fps,
        )
        original_size = (args.camera_width, args.camera_height)

    if args.dist_coeffs:
        dist_coeffs = np.load(args.dist_coeffs).astype(np.float64)
    elif args.input:
        dist_coeffs = DEFAULT_REALSENSE_DIST_COEFFS.copy()
    else:
        _, dist_coeffs = get_color_camera_intrinsics(
            width=args.camera_width,
            height=args.camera_height,
            fps=args.camera_fps,
        )

    return camera_matrix, dist_coeffs, original_size


def get_source_samples(args):
    """Get one or more RGB/depth samples and the intrinsics used by them."""
    if args.input:
        camera_matrix, dist_coeffs, original_size = load_intrinsics(args)
        samples = []
        for image_path, z_map_path in collect_file_pairs(args.input, args.z_map):
            image, z_map = load_file_inputs(image_path, z_map_path)
            samples.append(
                {
                    "image": image,
                    "z_map": z_map,
                    "source_name": image_path.stem,
                    "image_path": image_path,
                    "z_map_path": z_map_path,
                    "camera_matrix": camera_matrix,
                    "dist_coeffs": dist_coeffs,
                    "intrinsics_size": original_size,
                }
            )
        return samples

    image, z_map = capture_rgb_and_depth(
        width=args.camera_width,
        height=args.camera_height,
        fps=args.camera_fps,
        debug=args.show,
    )
    camera_matrix, dist_coeffs = get_color_camera_intrinsics(
        width=args.camera_width,
        height=args.camera_height,
        fps=args.camera_fps,
    )
    return [
        {
            "image": image,
            "z_map": z_map,
            "source_name": "camera",
            "image_path": None,
            "z_map_path": None,
            "camera_matrix": camera_matrix,
            "dist_coeffs": dist_coeffs,
            "intrinsics_size": (args.camera_width, args.camera_height),
        }
    ]


def build_output_paths(output_dir, source_name="camera"):
    """Build optional output paths for the processed RGB image and depth map."""
    if not output_dir:
        return None, None

    output_folder = Path(output_dir)
    output_folder.mkdir(parents=True, exist_ok=True)
    return output_folder / f"{source_name}_processed.png", output_folder / f"{source_name}_processed_z.npy"


def build_corrected_detections_for_validation(corrected_df):
    """Expose corrected centers through the x/y columns expected by validate_geometry."""
    detected_df = corrected_df.copy()
    detected_df["x"] = detected_df["x_corrected"]
    detected_df["y"] = detected_df["y_corrected"]
    return detected_df


def run_validation(expected_csv_path, corrected_df, processed_image, max_dist_px, show_error_plot):
    """Validate corrected component centers against expected Gerber centers."""
    expected_df = pd.read_csv(expected_csv_path)
    detected_df = build_corrected_detections_for_validation(corrected_df)

    validation_df, extras_df = validate_geometry(
        expected_df=expected_df,
        detected_df=detected_df,
        max_dist_px=max_dist_px,
    )
    summary = summarize_validation(validation_df, extras_df)

    if show_error_plot and summary["image_status"] != "OK":
        plot_only_errors(
            image=processed_image,
            validation_df=validation_df,
            extras_df=extras_df,
        )

    return {
        "expected_df": expected_df,
        "detected_df": detected_df,
        "validation_df": validation_df,
        "extras_df": extras_df,
        "errors_df": build_error_list(validation_df, extras_df),
        "summary": summary,
    }


def process_sample(args, sample, fiducial_model, validation_model, base_image, show_source_name=False):
    """Run preprocessing, height correction, and validation for one RGB/depth sample."""
    output_image_path, output_z_path = build_output_paths(args.output_dir, sample["source_name"])

    processed = process_image(
        image=sample["image"],
        z_map=sample["z_map"],
        model=fiducial_model,
        base_image=base_image,
        dst_points=args.dst_points,
        output_path=str(output_image_path) if output_image_path else None,
        output_z_path=str(output_z_path) if output_z_path else None,
        preprocess=not args.skip_preprocess,
        show_steps=args.show,
        conf=args.conf,
        roi_frac_w=args.roi_frac_w,
        roi_frac_h=args.roi_frac_h,
        min_area=args.min_area,
        max_area=args.max_area,
    )

    processed_image = processed["warped_image"] if processed["warped_image"] is not None else processed["preprocessed_image"]
    processed_z = processed["warped_z"] if processed["warped_z"] is not None else processed["preprocessed_z"]

    if processed_image is None or processed_z is None:
        raise RuntimeError(f"RGB image and depth map could not be processed: {sample['source_name']}")

    detections_df = get_depth_correction_yolo_detections(
        model=validation_model,
        image=processed_image,
        conf_threshold=args.validation_conf,
        imgsz=args.validation_imgsz,
    )
    corrected_df, scaled_camera_matrix, z_pcb_global = correct_yolo_detections_with_depth(
        detections_df=detections_df,
        image=processed_image,
        z_map=processed_z,
        camera_matrix=sample["camera_matrix"],
        dist_coeffs=sample["dist_coeffs"],
        original_intrinsics_size=sample["intrinsics_size"],
        pcb_depth_percentile=args.pcb_depth_percentile,
        top_component_percentile=args.top_component_percentile,
        inner_ratio=args.inner_ratio,
        max_reasonable_height_m=args.max_height_m,
    )

    validation = run_validation(
        expected_csv_path=args.expected_csv,
        corrected_df=corrected_df,
        processed_image=processed_image,
        max_dist_px=args.max_dist_px,
        show_error_plot=not args.hide_error_plot,
    )

    if args.show:
        print(f"\nDebug source: {sample['source_name']}")
        print("YOLO detections:")
        print(detections_df)
        print("Corrected detections:")
        print(corrected_df)
        print("Scaled camera matrix:")
        print(scaled_camera_matrix)
        print(f"Global PCB depth: {z_pcb_global:.6f} m")
        print("Validation result for each expected position:")
        print(validation["validation_df"])
        print("Extra or incorrectly positioned detections:")
        print(validation["extras_df"])
        plot_detected_corrected_expected(
            image=processed_image,
            corrected_df=corrected_df,
            expected_df=validation["expected_df"],
            validation_df=validation["validation_df"],
            show_labels=True,
            draw_links=True,
            only_errors=False,
        )

    status_prefix = f"{sample['source_name']} | " if show_source_name else ""
    print(f"{status_prefix}Validation status: {validation['summary']['image_status']}")
    if not validation["errors_df"].empty:
        print_error_list(validation["errors_df"])

    return {
        "processed": processed,
        "detections_df": detections_df,
        "corrected_df": corrected_df,
        "validation": validation,
        "scaled_camera_matrix": scaled_camera_matrix,
        "z_pcb_global": z_pcb_global,
    }


def main():
    """Run the toma 2 inspection flow."""
    args = build_parser().parse_args()

    samples = get_source_samples(args)

    if args.save_capture and args.output_dir and len(samples) == 1 and samples[0]["image_path"] is None:
        saved_capture = save_rgb_and_depth(samples[0]["image"], samples[0]["z_map"], args.output_dir)
        if args.show:
            print("Raw capture saved:")
            for name, path in saved_capture.items():
                print(f"  {name}: {path}")

    fiducial_model = load_yolo_model(args.fiducial_model)
    validation_model = load_yolo_model(args.validation_model)

    base_image = cv2.imread(args.base_image) if args.base_image else None
    if args.base_image and base_image is None:
        raise ValueError(f"Could not load base image: {args.base_image}")

    show_source_name = len(samples) > 1
    for sample in samples:
        process_sample(
            args=args,
            sample=sample,
            fiducial_model=fiducial_model,
            validation_model=validation_model,
            base_image=base_image,
            show_source_name=show_source_name,
        )


if __name__ == "__main__":
    main()
