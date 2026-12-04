"""CLI to check LED polarity using contour or ROI analysis."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from leds import analyze_polarity_contour, analyze_polarity_roi


def parse_roi(raw_roi):
    """Parse ROI coordinates from 'x,y,w,h' into integer values."""
    try:
        roi_coords = tuple(int(value) for value in raw_roi.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("ROI must use integer coordinates: 'x,y,w,h'.") from error

    if len(roi_coords) != 4:
        raise argparse.ArgumentTypeError("ROI must contain exactly four values: 'x,y,w,h'.")

    return roi_coords


def build_parser():
    parser = argparse.ArgumentParser(description="Check LED polarity using contour or ROI analysis.")
    parser.add_argument("--file-name", required=True, help="Image file name.")
    parser.add_argument("--file-path", required=True, help="Folder containing the image.")
    parser.add_argument(
        "--analysis-type",
        choices=["contour", "roi"],
        default="contour",
        help="Analysis type to run: contour or ROI.",
    )
    parser.add_argument(
        "--roi",
        type=parse_roi,
        help="ROI coordinates for ROI analysis using 'x,y,w,h'.",
    )
    parser.add_argument(
        "--expected-anode",
        choices=["right", "left"],
        default="right",
        help="Expected anode position.",
    )
    return parser


def main():
    args = build_parser().parse_args()
    expected_anode_on_right = args.expected_anode == "right"

    if args.analysis_type == "contour":
        polarity_right, _ = analyze_polarity_contour(
            file_name=args.file_name,
            file_path=args.file_path,
        )
    else:
        if args.roi is None:
            raise ValueError("ROI analysis requires the --roi argument using 'x,y,w,h'.")

        polarity_right = analyze_polarity_roi(
            file_name=args.file_name,
            file_path=args.file_path,
            roi_coords=args.roi,
        )

    is_correct = False if polarity_right is None else polarity_right == expected_anode_on_right

    print(f"analysis_type: {args.analysis_type}")
    print(f"detected_anode: {'right' if polarity_right else 'left' if polarity_right is not None else 'unknown'}")
    print(f"expected_anode: {args.expected_anode}")
    print(is_correct)


if __name__ == "__main__":
    main()
