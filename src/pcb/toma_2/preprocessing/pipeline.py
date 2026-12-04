"""PCB preprocessing flow: crop, fiducial detection, and homography."""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from common.config import DEFAULT_BASE_IMAGE_PATH, DEFAULT_DST_POINTS, DEFAULT_FIDUCIAL_MODEL_PATH_2
from .crop_and_straighten import crop_and_straighten_pcb
from .fiducial_detection import detect_corner_blobs_from_model
from .homography import apply_homography, apply_homography_to_image_and_zmap, compute_homography

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def load_default_model(model_path=DEFAULT_FIDUCIAL_MODEL_PATH_2):
    """Load the default YOLO fiducial model for toma 2."""
    from ultralytics import YOLO

    model_file = Path(model_path)
    if not model_file.exists():
        raise FileNotFoundError(f"YOLO model was not found: {model_file}")

    return YOLO(str(model_file))


def load_default_base_image(base_image_path=DEFAULT_BASE_IMAGE_PATH):
    """Load the default base image used as the homography output reference."""
    base_image_file = Path(base_image_path)
    base_image = cv2.imread(str(base_image_file))
    if base_image is None:
        raise FileNotFoundError(f"Could not load base image: {base_image_file}")

    return base_image


def process_image(
    image,
    z_map=None,
    model=None,
    base_image=None,
    dst_points=None,
    output_path=None,
    output_z_path=None,
    preprocess=True,
    show_steps=False,
    use_project_defaults=False,
    **homography_kwargs,
):
    """
    Process a PCB image.

    When `preprocess` is True, the board is cropped and straightened first.
    When `z_map` is provided, the same crop/rotation and homography are applied
    to the numeric depth/height map.
    When `model`, `base_image`, and `dst_points` are available, fiducials are
    detected and the homography is applied.
    """
    if use_project_defaults:
        model = model if model is not None else load_default_model()
        base_image = base_image if base_image is not None else load_default_base_image()
        dst_points = dst_points if dst_points is not None else DEFAULT_DST_POINTS

    if preprocess and z_map is not None:
        working_image, working_z = crop_and_straighten_pcb(
            image,
            z_map=z_map,
            debug=show_steps,
            verbose=show_steps,
        )
    elif preprocess:
        working_image = crop_and_straighten_pcb(image, debug=show_steps, verbose=show_steps)
        working_z = None
    else:
        working_image = image
        working_z = z_map

    if working_image is None:
        return {
            "preprocessed_image": None,
            "preprocessed_z": None,
            "homography": None,
            "warped_image": None,
            "warped_z": None,
        }

    if model is None or base_image is None or dst_points is None:
        if output_path:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(output_file), working_image)

        if output_z_path and working_z is not None:
            output_z_file = Path(output_z_path)
            output_z_file.parent.mkdir(parents=True, exist_ok=True)
            np.save(str(output_z_file), working_z)

        return {
            "preprocessed_image": working_image,
            "preprocessed_z": working_z,
            "homography": None,
            "warped_image": None,
            "warped_z": None,
        }

    detection = detect_corner_blobs_from_model(
        image=working_image,
        model=model,
        show=show_steps,
        verbose=show_steps,
        **homography_kwargs,
    )
    homography_matrix = compute_homography(detection["points_list"], dst_points)
    if working_z is not None:
        warped_image, warped_z = apply_homography_to_image_and_zmap(
            image=working_image,
            z_map=working_z,
            homography_matrix=homography_matrix,
            base_image=base_image,
        )
    else:
        warped_image = apply_homography(working_image, homography_matrix, base_image)
        warped_z = None

    if output_path:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_file), warped_image)
        if show_steps:
            print(f"Warped image saved to: {output_file}")

    if output_z_path and warped_z is not None:
        output_z_file = Path(output_z_path)
        output_z_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(output_z_file), warped_z)
        if show_steps:
            print(f"Warped z_map saved to: {output_z_file}")

    if show_steps:
        plt.figure(figsize=(12, 10))
        plt.imshow(cv2.cvtColor(warped_image, cv2.COLOR_BGR2RGB))
        plt.title("Debug: Image after homography")
        plt.axis("off")
        plt.show()
        if warped_z is not None:
            plt.figure(figsize=(12, 10))
            plt.imshow(warped_z, cmap="viridis")
            plt.colorbar(label="Depth / height")
            plt.title("Debug: z_map after homography")
            plt.axis("off")
            plt.show()

    homography_result = {
        "detection": detection,
        "H": homography_matrix,
        "warped_image": warped_image,
        "warped_z": warped_z,
    }

    return {
        "preprocessed_image": working_image,
        "preprocessed_z": working_z,
        "homography": homography_result,
        "warped_image": warped_image,
        "warped_z": warped_z,
    }


def process_pcb_image(image, **kwargs):
    """Run the full PCB processing flow and return the final processed image."""
    result = process_image(image=image, **kwargs)
    final_image = result["warped_image"] if result["warped_image"] is not None else result["preprocessed_image"]
    final_z = result["warped_z"] if result["warped_z"] is not None else result["preprocessed_z"]

    if kwargs.get("z_map") is not None:
        return final_image, final_z

    return final_image


def process_image_file(input_path, output_dir, model=None, base_image=None, dst_points=None, **kwargs):
    """Load, process, and save one image from disk."""
    input_file = Path(input_path)
    output_folder = Path(output_dir)
    output_folder.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(input_file))
    if image is None:
        raise ValueError(f"Could not load image: {input_file}")

    output_path = output_folder / f"{input_file.stem}_processed{input_file.suffix}"
    result = process_image(
        image=image,
        model=model,
        base_image=base_image,
        dst_points=dst_points,
        output_path=str(output_path),
        **kwargs,
    )
    result["input_path"] = str(input_file)
    result["output_path"] = str(output_path)
    return result


def process_image_batch(input_path, output_dir, model=None, base_image=None, dst_points=None, **kwargs):
    """Process one image or every valid image in a folder."""
    input_file = Path(input_path)

    if input_file.is_file():
        return [
            process_image_file(
                input_file,
                output_dir,
                model=model,
                base_image=base_image,
                dst_points=dst_points,
                **kwargs,
            )
        ]

    if not input_file.is_dir():
        raise ValueError(f"Input path does not exist: {input_file}")

    results = []
    image_paths = sorted(path for path in input_file.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)
    for image_path in image_paths:
        results.append(
            process_image_file(
                image_path,
                output_dir,
                model=model,
                base_image=base_image,
                dst_points=dst_points,
                **kwargs,
            )
        )

    return results
