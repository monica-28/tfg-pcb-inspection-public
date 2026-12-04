"""Default project paths and reference points."""

from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_FIDUCIAL_MODEL_PATH_1 = PROJECT_ROOT / "models" / "pcb" / "toma_1" / "modfiducial.pt"
DEFAULT_MODEL_PATH_1 = PROJECT_ROOT / "models" / "pcb" / "toma_1" / "best.pt"
DEFAULT_EXPECTED_POSITIONS_CSV = PROJECT_ROOT / "data" / "pcbs" / "expected_positions_from_gerber.csv"

DEFAULT_FIDUCIAL_MODEL_PATH_2 = PROJECT_ROOT / "models" / "pcb" / "toma_2" / "modfiducial.pt"
DEFAULT_MODEL_PATH_2 = PROJECT_ROOT / "models" / "pcb" / "toma_2" / "best.pt"

# Intel RealSense color camera intrinsics captured at 1280x720.
DEFAULT_REALSENSE_INTRINSICS_SIZE = (1280, 720)
DEFAULT_REALSENSE_CAMERA_MATRIX = np.array(
    [
        [912.0357666, 0.0, 645.33508301],
        [0.0, 910.32165527, 372.01861572],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
DEFAULT_REALSENSE_DIST_COEFFS = np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

# Gerber reference image for homography and fiducial destination coordinates.
DEFAULT_BASE_IMAGE_PATH = PROJECT_ROOT / "data" / "pcbs" / "base_image.png"
# Supply private reference coordinates with --dst-points.
DEFAULT_DST_POINTS = None
