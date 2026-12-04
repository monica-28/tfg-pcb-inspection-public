"""Correct YOLO component centers using aligned depth information."""

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def valid_values(depth_map):
    """Return finite positive values from a depth map."""
    values = depth_map[np.isfinite(depth_map)]
    return values[values > 0]


def crop_inner_bbox(z_map, bbox, inner_ratio=0.8):
    """
    Crop the central area of a bounding box to avoid borders and background.

    Args:
        z_map (numpy.ndarray): Depth or height map.
        bbox (tuple): Bounding box as (x1, y1, x2, y2).
        inner_ratio (float): Fraction of the bbox kept around its center.

    Returns:
        numpy.ndarray | None: Cropped central depth region.
    """
    x1, y1, x2, y2 = bbox

    map_h, map_w = z_map.shape[:2]

    x1 = int(np.clip(x1, 0, map_w - 1))
    x2 = int(np.clip(x2, 0, map_w))
    y1 = int(np.clip(y1, 0, map_h - 1))
    y2 = int(np.clip(y2, 0, map_h))

    width = x2 - x1
    height = y2 - y1

    if width <= 1 or height <= 1:
        return None

    margin_x = int((1 - inner_ratio) * width / 2)
    margin_y = int((1 - inner_ratio) * height / 2)

    inner_x1 = x1 + margin_x
    inner_y1 = y1 + margin_y
    inner_x2 = x2 - margin_x
    inner_y2 = y2 - margin_y

    if inner_x2 <= inner_x1 or inner_y2 <= inner_y1:
        return None

    return z_map[inner_y1:inner_y2, inner_x1:inner_x2]


def estimate_global_pcb_depth(z_map, pcb_depth_percentile=95):
    """
    Estimate the global PCB plane depth.

    In a depth map, smaller values are closer to the camera and larger values
    are farther away. A high percentile is therefore used as the PCB plane
    reference.
    """
    values = valid_values(z_map)

    if len(values) == 0:
        return np.nan

    return float(np.percentile(values, pcb_depth_percentile))


def scale_bbox_from_image_to_depth(bbox_img, image_shape, depth_shape):
    """Scale one image-space bounding box to depth-map coordinates."""
    img_h, img_w = image_shape[:2]
    depth_h, depth_w = depth_shape[:2]

    scale_x = depth_w / img_w
    scale_y = depth_h / img_h

    x1, y1, x2, y2 = bbox_img

    return (
        int(round(x1 * scale_x)),
        int(round(y1 * scale_y)),
        int(round(x2 * scale_x)),
        int(round(y2 * scale_y)),
    )


def estimate_max_height_from_depth_global_pcb(
    z_map,
    bbox_depth,
    z_pcb_global,
    top_component_percentile=1,
    inner_ratio=0.8,
    max_reasonable_height_m=0.08,
):
    """
    Estimate component height from a global PCB plane depth.

    Height is computed as:
        global PCB depth - component top depth
    """
    roi_component = crop_inner_bbox(
        z_map,
        bbox_depth,
        inner_ratio=inner_ratio,
    )

    if roi_component is None:
        return np.nan, np.nan

    component_values = valid_values(roi_component)

    if len(component_values) == 0:
        return np.nan, np.nan

    z_component_top = np.percentile(component_values, top_component_percentile)
    max_height_m = z_pcb_global - z_component_top
    max_height_m = max(0, max_height_m)

    if max_reasonable_height_m is not None:
        max_height_m = min(max_height_m, max_reasonable_height_m)

    z_component_top = z_pcb_global - max_height_m

    return float(max_height_m), float(z_component_top)


def scale_intrinsics(camera_matrix, original_size, new_size):
    """
    Scale a camera intrinsic matrix when image resolution changes.

    Args:
        camera_matrix (numpy.ndarray): Original 3x3 intrinsic matrix.
        original_size (tuple): Original size as (width, height).
        new_size (tuple): New size as (width, height).
    """
    original_w, original_h = original_size
    new_w, new_h = new_size

    scale_x = new_w / original_w
    scale_y = new_h / original_h

    scaled_matrix = camera_matrix.copy().astype(np.float64)
    scaled_matrix[0, 0] *= scale_x
    scaled_matrix[1, 1] *= scale_y
    scaled_matrix[0, 2] *= scale_x
    scaled_matrix[1, 2] *= scale_y

    return scaled_matrix


def undistort_points_pixels(points_xy, camera_matrix, dist_coeffs):
    """
    Correct optical distortion for 2D points and return pixel coordinates.

    If distortion coefficients are zero, the result is practically unchanged.
    """
    points_xy = np.asarray(points_xy, dtype=np.float64).reshape(-1, 1, 2)

    undistorted = cv2.undistortPoints(
        points_xy,
        cameraMatrix=camera_matrix,
        distCoeffs=dist_coeffs,
        P=camera_matrix,
    )

    return undistorted.reshape(-1, 2)


def correct_point_height_to_pcb_plane(x, y, camera_matrix, z_pcb_global, z_component_top):
    """
    Correct apparent displacement caused by component height.

    Simplified pinhole model:
        x_pcb = cx + (x - cx) * (z_component_top / z_pcb_global)
        y_pcb = cy + (y - cy) * (z_component_top / z_pcb_global)
    """
    if not np.isfinite(z_pcb_global) or z_pcb_global <= 0:
        return x, y

    if not np.isfinite(z_component_top) or z_component_top <= 0:
        return x, y

    cx = camera_matrix[0, 2]
    cy = camera_matrix[1, 2]

    scale = z_component_top / z_pcb_global

    x_corrected = cx + (x - cx) * scale
    y_corrected = cy + (y - cy) * scale

    return float(x_corrected), float(y_corrected)


def detections_from_ultralytics_result(result):
    """
    Convert one Ultralytics YOLO result to a DataFrame.

    Returns:
        pandas.DataFrame: class_id, class, confidence, x1, y1, x2, y2, x, y.
    """
    boxes = result.boxes

    if boxes is None or len(boxes) == 0:
        return pd.DataFrame(columns=["class_id", "class", "confidence", "x1", "y1", "x2", "y2", "x", "y"])

    xyxy = boxes.xyxy.cpu().numpy()
    confidence = boxes.conf.cpu().numpy()
    class_ids = boxes.cls.cpu().numpy().astype(int)

    names = result.names
    rows = []

    for bbox, score, class_id in zip(xyxy, confidence, class_ids):
        x1, y1, x2, y2 = bbox
        class_name = names[class_id] if isinstance(names, dict) else str(class_id)

        rows.append(
            {
                "class_id": class_id,
                "class": class_name,
                "confidence": float(score),
                "x1": float(x1),
                "y1": float(y1),
                "x2": float(x2),
                "y2": float(y2),
                "x": float((x1 + x2) / 2),
                "y": float((y1 + y2) / 2),
            }
        )

    return pd.DataFrame(rows)


def get_yolo_detections(model, image, conf_threshold=0.25, imgsz=960):
    """Run YOLO on an image and return detections as a DataFrame."""
    results = model.predict(
        source=image,
        conf=conf_threshold,
        imgsz=imgsz,
        verbose=False,
    )

    return detections_from_ultralytics_result(results[0])


def correct_yolo_detections_with_depth(
    detections_df,
    image,
    z_map,
    camera_matrix,
    dist_coeffs,
    original_intrinsics_size,
    pcb_depth_percentile=95,
    top_component_percentile=1,
    inner_ratio=0.8,
    max_reasonable_height_m=0.08,
):
    """
    Correct YOLO detection centers using camera intrinsics and depth data.

    Args:
        detections_df (pandas.DataFrame): Must contain x1, y1, x2, y2, x, y.
        image (numpy.ndarray): RGB/BGR image aligned with z_map.
        z_map (numpy.ndarray): Depth map in meters.
        camera_matrix (numpy.ndarray): Original intrinsic matrix.
        dist_coeffs (numpy.ndarray): Distortion coefficients.
        original_intrinsics_size (tuple): Intrinsics resolution as (width, height).

    Returns:
        tuple: corrected_df, scaled_camera_matrix, global PCB depth.
    """
    if image is None:
        raise ValueError("Image is None.")

    if z_map is None:
        raise ValueError("Depth z_map is None.")

    required_columns = {"x1", "y1", "x2", "y2", "x", "y"}
    missing_columns = required_columns - set(detections_df.columns)
    if missing_columns:
        raise ValueError(f"Missing detection columns: {missing_columns}")

    img_h, img_w = image.shape[:2]
    current_size = (img_w, img_h)

    scaled_camera_matrix = scale_intrinsics(
        camera_matrix=camera_matrix,
        original_size=original_intrinsics_size,
        new_size=current_size,
    )

    z_pcb_global = estimate_global_pcb_depth(
        z_map,
        pcb_depth_percentile=pcb_depth_percentile,
    )

    if not np.isfinite(z_pcb_global):
        raise ValueError("Could not estimate global PCB depth.")

    if detections_df.empty:
        return detections_df.copy(), scaled_camera_matrix, z_pcb_global

    corrected_rows = []
    points = detections_df[["x", "y"]].to_numpy(dtype=np.float64)
    points_undistorted = undistort_points_pixels(points, scaled_camera_matrix, dist_coeffs)

    for index, (_, detection) in enumerate(detections_df.iterrows()):
        x_undistorted, y_undistorted = points_undistorted[index]

        bbox_img = (
            detection["x1"],
            detection["y1"],
            detection["x2"],
            detection["y2"],
        )
        bbox_depth = scale_bbox_from_image_to_depth(
            bbox_img=bbox_img,
            image_shape=image.shape,
            depth_shape=z_map.shape,
        )

        height_m, z_component_top = estimate_max_height_from_depth_global_pcb(
            z_map=z_map,
            bbox_depth=bbox_depth,
            z_pcb_global=z_pcb_global,
            top_component_percentile=top_component_percentile,
            inner_ratio=inner_ratio,
            max_reasonable_height_m=max_reasonable_height_m,
        )

        x_corrected, y_corrected = correct_point_height_to_pcb_plane(
            x=x_undistorted,
            y=y_undistorted,
            camera_matrix=scaled_camera_matrix,
            z_pcb_global=z_pcb_global,
            z_component_top=z_component_top,
        )

        row = detection.copy()
        row["x_original"] = detection["x"]
        row["y_original"] = detection["y"]
        row["x_undistorted"] = x_undistorted
        row["y_undistorted"] = y_undistorted
        row["x_corrected"] = x_corrected
        row["y_corrected"] = y_corrected
        row["z_pcb_global_m"] = z_pcb_global
        row["z_component_top_m"] = z_component_top
        row["height_estimated_m"] = height_m
        row["height_estimated_mm"] = height_m * 1000 if np.isfinite(height_m) else np.nan
        row["bbox_depth_x1"] = bbox_depth[0]
        row["bbox_depth_y1"] = bbox_depth[1]
        row["bbox_depth_x2"] = bbox_depth[2]
        row["bbox_depth_y2"] = bbox_depth[3]

        corrected_rows.append(row)

    corrected_df = pd.DataFrame(corrected_rows)

    return corrected_df, scaled_camera_matrix, z_pcb_global


def get_corrected_detection_centers(
    model,
    image,
    z_map,
    camera_matrix,
    dist_coeffs,
    original_intrinsics_size,
    conf_threshold=0.25,
    imgsz=960,
    pcb_depth_percentile=95,
    top_component_percentile=1,
    inner_ratio=0.8,
    max_reasonable_height_m=0.08,
):
    """
    Run YOLO and return detections with depth-corrected centers.

    This function stops at corrected center computation. It does not load
    expected Gerber positions and does not match detections against positions.
    """
    detections_df = get_yolo_detections(
        model=model,
        image=image,
        conf_threshold=conf_threshold,
        imgsz=imgsz,
    )

    corrected_df, scaled_camera_matrix, z_pcb_global = correct_yolo_detections_with_depth(
        detections_df=detections_df,
        image=image,
        z_map=z_map,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        original_intrinsics_size=original_intrinsics_size,
        pcb_depth_percentile=pcb_depth_percentile,
        top_component_percentile=top_component_percentile,
        inner_ratio=inner_ratio,
        max_reasonable_height_m=max_reasonable_height_m,
    )

    return {
        "detections_df": detections_df,
        "corrected_df": corrected_df,
        "camera_matrix_scaled": scaled_camera_matrix,
        "z_pcb_global": z_pcb_global,
    }


def plot_detected_corrected_expected(
    image,
    corrected_df,
    expected_df,
    validation_df=None,
    figsize=(12, 8),
    show_labels=False,
    draw_links=True,
    only_errors=False,
):
    """
    Plot original YOLO centers, height-corrected centers, and expected centers.

    Args:
        image (numpy.ndarray | None): BGR image. If None, only points are drawn.
        corrected_df (pandas.DataFrame): Must contain x_original, y_original,
            x_corrected, y_corrected, and class.
        expected_df (pandas.DataFrame): Must contain x, y, class, and position_id.
        validation_df (pandas.DataFrame | None): Optional validation result.
        figsize (tuple): Matplotlib figure size.
        show_labels (bool): Show class/position labels next to points.
        draw_links (bool): Draw original-to-corrected and corrected-to-expected links.
        only_errors (bool): If True and validation_df is provided, show only non-OK rows.
    """
    plt.figure(figsize=figsize)

    if image is not None:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        plt.imshow(image_rgb)
    else:
        plt.gca().invert_yaxis()

    corrected_plot_df = corrected_df.copy()
    expected_plot_df = expected_df.copy()
    validation_plot_df = None if validation_df is None else validation_df.copy()

    if only_errors and validation_plot_df is not None:
        validation_plot_df = validation_plot_df[validation_plot_df["status"] != "OK"].copy()
        corrected_plot_df, expected_plot_df = _filter_height_plot_errors(
            corrected_plot_df=corrected_plot_df,
            expected_plot_df=expected_plot_df,
            validation_plot_df=validation_plot_df,
        )

    _plot_expected_centers(expected_plot_df, show_labels=show_labels)
    _plot_original_and_corrected_centers(corrected_plot_df, show_labels=show_labels)

    if draw_links:
        _plot_original_to_corrected_links(corrected_plot_df)
        if validation_plot_df is not None:
            _plot_corrected_to_expected_links(validation_plot_df)

    plt.title("Debug: Detected, height-corrected, and expected centers")
    plt.xlabel("x [px]")
    plt.ylabel("y [px]")
    plt.legend()
    plt.axis("equal")
    plt.tight_layout()
    plt.show()


def _filter_height_plot_errors(corrected_plot_df, expected_plot_df, validation_plot_df):
    """Keep only corrected and expected points that appear in non-OK validation rows."""
    error_detected = validation_plot_df[validation_plot_df["detected_x"].notna()][["detected_x", "detected_y"]]
    error_expected = validation_plot_df[validation_plot_df["expected_x"].notna()][["expected_x", "expected_y"]]

    if len(error_detected) > 0:
        corrected_mask = corrected_plot_df.apply(
            lambda row: (
                (
                    np.isclose(error_detected["detected_x"], row["x_corrected"])
                    & np.isclose(error_detected["detected_y"], row["y_corrected"])
                ).any()
            ),
            axis=1,
        )
        corrected_plot_df = corrected_plot_df[corrected_mask].copy()
    else:
        corrected_plot_df = corrected_plot_df.iloc[0:0].copy()

    if len(error_expected) > 0:
        expected_mask = expected_plot_df.apply(
            lambda row: (
                (
                    np.isclose(error_expected["expected_x"], row["x"])
                    & np.isclose(error_expected["expected_y"], row["y"])
                ).any()
            ),
            axis=1,
        )
        expected_plot_df = expected_plot_df[expected_mask].copy()
    else:
        expected_plot_df = expected_plot_df.iloc[0:0].copy()

    return corrected_plot_df, expected_plot_df


def _plot_expected_centers(expected_plot_df, show_labels=False):
    """Draw Gerber expected centers."""
    if expected_plot_df.empty:
        return

    plt.scatter(
        expected_plot_df["x"],
        expected_plot_df["y"],
        marker="s",
        s=60,
        label="Expected",
        alpha=0.9,
    )

    if show_labels:
        for _, row in expected_plot_df.iterrows():
            label = f'{row.get("class", "")}'
            if "position_id" in row:
                label += f' {row["position_id"]}'
            plt.text(row["x"] + 4, row["y"] + 4, label, fontsize=7)


def _plot_original_and_corrected_centers(corrected_plot_df, show_labels=False):
    """Draw original YOLO centers and height-corrected centers."""
    if corrected_plot_df.empty:
        return

    plt.scatter(
        corrected_plot_df["x_original"],
        corrected_plot_df["y_original"],
        marker="o",
        s=40,
        label="Detected",
        alpha=0.9,
    )
    plt.scatter(
        corrected_plot_df["x_corrected"],
        corrected_plot_df["y_corrected"],
        marker="x",
        s=70,
        label="Height-corrected",
        alpha=0.9,
    )

    if show_labels:
        for _, row in corrected_plot_df.iterrows():
            label = f'{row.get("class", "")}'
            plt.text(row["x_corrected"] + 4, row["y_corrected"] + 4, label, fontsize=7)


def _plot_original_to_corrected_links(corrected_plot_df):
    """Draw links from original detected centers to height-corrected centers."""
    if corrected_plot_df.empty:
        return

    for _, row in corrected_plot_df.iterrows():
        x_original, y_original = row["x_original"], row["y_original"]
        x_corrected, y_corrected = row["x_corrected"], row["y_corrected"]

        if np.isfinite([x_original, y_original, x_corrected, y_corrected]).all():
            plt.plot([x_original, x_corrected], [y_original, y_corrected], linewidth=1, alpha=0.7)


def _plot_corrected_to_expected_links(validation_plot_df):
    """Draw links from corrected detected centers to expected centers."""
    for _, row in validation_plot_df.iterrows():
        x_corrected = row.get("detected_x_corrected", row.get("detected_x", np.nan))
        y_corrected = row.get("detected_y_corrected", row.get("detected_y", np.nan))
        expected_x = row.get("expected_x", np.nan)
        expected_y = row.get("expected_y", np.nan)

        if np.isfinite([x_corrected, y_corrected, expected_x, expected_y]).all():
            plt.plot(
                [x_corrected, expected_x],
                [y_corrected, expected_y],
                linestyle="--",
                linewidth=1,
                alpha=0.8,
            )
