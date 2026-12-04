"""CLI to run PCB preprocessing and optional geometric validation."""

import argparse
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common.config import (
    DEFAULT_BASE_IMAGE_PATH,
    DEFAULT_DST_POINTS,
    DEFAULT_EXPECTED_POSITIONS_CSV,
    DEFAULT_FIDUCIAL_MODEL_PATH_1,
    DEFAULT_MODEL_PATH_1,
)
from pcb.toma_1.preprocessing.pipeline import IMAGE_EXTENSIONS, process_image
from pcb.toma_1.validation import print_error_list, run_geometric_validation


def parse_dst_points(raw_points):
    """Convert 'x,y;x,y;x,y;x,y' into a list of four points."""
    points = []
    for raw_point in raw_points.split(";"):
        x_raw, y_raw = raw_point.split(",")
        points.append((float(x_raw), float(y_raw)))

    if len(points) != 4:
        raise argparse.ArgumentTypeError("Exactly 4 points are expected: 'x,y;x,y;x,y;x,y'.")

    return points


def build_parser():
    """Build the command line interface."""
    parser = argparse.ArgumentParser(description="Preprocess PCB images and optionally validate component geometry.")
    parser.add_argument("--input", required=True, help="Input image or folder.")
    parser.add_argument("--output-dir", help="Optional folder where processed images will be saved.")
    parser.add_argument("--model", default=str(DEFAULT_FIDUCIAL_MODEL_PATH_1), help="YOLO model used for fiducial detection.")
    parser.add_argument(
        "--base-image",
        default=str(DEFAULT_BASE_IMAGE_PATH),
        help="Base image used to define the homography output size.",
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
    parser.add_argument("--min-area", type=float, default=20, help="Minimum blob area.")
    parser.add_argument("--max-area", type=float, default=1000, help="Maximum blob area.")
    parser.add_argument("--skip-preprocess", action="store_true", help="Skip crop and straightening before homography.")
    parser.add_argument("--show", action="store_true", help="Show intermediate steps.")
    parser.add_argument("--validate", action="store_true", help="Run geometric validation on each processed image.")
    parser.add_argument(
        "--expected-csv",
        default=str(DEFAULT_EXPECTED_POSITIONS_CSV),
        help="CSV with expected component positions for geometric validation.",
    )
    parser.add_argument("--validation-model", default=str(DEFAULT_MODEL_PATH_1), help="YOLO model used for component validation.")
    parser.add_argument("--validation-conf", type=float, default=0.25, help="YOLO confidence threshold for validation.")
    parser.add_argument("--validation-imgsz", type=int, default=960, help="YOLO image size for validation.")
    parser.add_argument("--max-dist-px", type=float, default=100, help="Maximum allowed center distance in pixels.")
    parser.add_argument("--hide-validation-plots", action="store_true", help="Hide validation plots.")
    return parser


def load_model(model_path):
    from ultralytics import YOLO

    return YOLO(model_path)


def collect_image_paths(input_path):
    """Collect one image path or all supported image paths in a folder."""
    input_file = Path(input_path)

    if input_file.is_file():
        return [input_file]

    if not input_file.is_dir():
        raise ValueError(f"Input path does not exist: {input_file}")

    return sorted(path for path in input_file.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)


def build_output_path(output_dir, input_path):
    """Build the output path for a processed image when saving is enabled."""
    if not output_dir:
        return None

    output_folder = Path(output_dir)
    output_folder.mkdir(parents=True, exist_ok=True)
    return output_folder / f"{input_path.stem}_processed{input_path.suffix}"


def main():
    args = build_parser().parse_args()

    model = load_model(args.model)
    base_image = cv2.imread(args.base_image) if args.base_image else None

    if args.base_image and base_image is None:
        raise ValueError(f"Could not load base image: {args.base_image}")

    image_paths = collect_image_paths(args.input)

    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")

        output_path = build_output_path(args.output_dir, image_path)
        result = process_image(
            image=image,
            model=model,
            base_image=base_image,
            dst_points=args.dst_points,
            output_path=str(output_path) if output_path else None,
            preprocess=not args.skip_preprocess,
            show_steps=args.show,
            conf=args.conf,
            roi_frac_w=args.roi_frac_w,
            roi_frac_h=args.roi_frac_h,
            min_area=args.min_area,
            max_area=args.max_area,
        )

        processed_image = result["warped_image"] if result["warped_image"] is not None else result["preprocessed_image"]
        if processed_image is None:
            raise RuntimeError(f"Image could not be processed: {image_path}")

        if args.show and output_path:
            print(f"Processed: {image_path} -> {output_path}")
        elif args.show:
            print(f"Processed in memory: {image_path}")

        if args.validate:
            validation = run_geometric_validation(
                expected_csv_path=args.expected_csv,
                model_path=args.validation_model,
                image=processed_image,
                conf_threshold=args.validation_conf,
                imgsz=args.validation_imgsz,
                max_dist_px=args.max_dist_px,
                show_detection_plot=args.show and not args.hide_validation_plots,
                show_error_plot=not args.hide_validation_plots,
                verbose=args.show,
            )
            print(f"Validation status: {validation['summary']['image_status']}")
            if not validation["errors_df"].empty:
                print_error_list(validation["errors_df"])
        elif not args.show:
            print("Processing status: OK")


if __name__ == "__main__":
    main()
