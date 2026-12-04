"""Validate detected PCB component centers against expected Gerber positions."""

import cv2
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd


def get_yolo_detections(model, image, conf_threshold=0.30, imgsz=640, show_plot=True):
    """
    Run YOLO on one image and return detected centers as a DataFrame.

    Returns:
        class_id
        class
        confidence
        x
        y
        x1, y1, x2, y2
        w, h
    """
    results = model(
        image,
        conf=conf_threshold,
        imgsz=imgsz,
        verbose=False,
    )

    detections = []

    for result in results:
        if result.boxes is None:
            continue

        boxes = result.boxes

        for box in boxes:
            class_id = int(box.cls[0].cpu().numpy())
            confidence = float(box.conf[0].cpu().numpy())

            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

            x_center = (x1 + x2) / 2
            y_center = (y1 + y2) / 2
            width = x2 - x1
            height = y2 - y1

            detections.append(
                {
                    "class_id": class_id,
                    "class": model.names[class_id],
                    "confidence": confidence,
                    "x": x_center,
                    "y": y_center,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "w": width,
                    "h": height,
                }
            )

    if show_plot and results:
        plotted_result = results[0].plot()
        plt.figure(figsize=(12, 12))
        plt.imshow(cv2.cvtColor(plotted_result, cv2.COLOR_BGR2RGB))
        plt.title("Debug: YOLO component detections")
        plt.axis("off")
        plt.show()

    return pd.DataFrame(detections)


def _build_missing_row(expected_row):
    """Build one validation row for an expected position without a matching detection."""
    return {
        "class_id": expected_row.get("class_id", None),
        "class": expected_row["class"],
        "position_id": expected_row["position_id"],
        "row": expected_row.get("row", None),
        "col": expected_row.get("col", None),
        "expected_x": expected_row["x"],
        "expected_y": expected_row["y"],
        "detected_x": np.nan,
        "detected_y": np.nan,
        "confidence": np.nan,
        "distance_px": np.nan,
        "status": "MISSING",
    }


def _build_validation_row(expected_row, detected_row, distance, status):
    """Build one validation row for an assigned expected/detected pair."""
    return {
        "class_id": expected_row.get("class_id", None),
        "class": expected_row["class"],
        "position_id": expected_row["position_id"],
        "row": expected_row.get("row", None),
        "col": expected_row.get("col", None),
        "expected_x": expected_row["x"],
        "expected_y": expected_row["y"],
        "detected_x": detected_row["x"],
        "detected_y": detected_row["y"],
        "confidence": detected_row["confidence"],
        "distance_px": distance,
        "status": status,
    }


def _assign_nearest_valid_pairs(dist_matrix, max_dist_px):
    """Assign expected and detected points by nearest valid one-to-one pairs."""
    candidate_pairs = []
    for exp_idx in range(dist_matrix.shape[0]):
        for det_idx in range(dist_matrix.shape[1]):
            distance = dist_matrix[exp_idx, det_idx]
            if distance <= max_dist_px:
                candidate_pairs.append((distance, exp_idx, det_idx))

    assigned_exp = set()
    assigned_det = set()
    assignments = []

    for distance, exp_idx, det_idx in sorted(candidate_pairs, key=lambda item: item[0]):
        if exp_idx in assigned_exp or det_idx in assigned_det:
            continue

        assigned_exp.add(exp_idx)
        assigned_det.add(det_idx)
        assignments.append((exp_idx, det_idx, distance))

    return assignments, assigned_exp, assigned_det


def validate_geometry(expected_df, detected_df, max_dist_px=50):
    """
    Validate whether detected centers are close to expected centers.

    For each class:
        - Compare expected centers with detected centers.
        - Assign detections to expected positions by minimizing distance.
        - Mark OK when the distance is below the threshold.
        - Mark MISSING when no close detection exists.
        - Mark EXTRA_OR_WRONG_POSITION for detections that are not assigned.

    Returns:
        validation_df: status for each expected position.
        extras_df: detections that do not match any expected position.
    """
    validation_rows = []
    extra_rows = []

    expected_df = expected_df.copy()
    detected_df = detected_df.copy()

    if detected_df.empty:
        # If there are no detections, every expected position is missing.
        for _, expected_row in expected_df.iterrows():
            validation_rows.append(_build_missing_row(expected_row))

        return pd.DataFrame(validation_rows), pd.DataFrame(extra_rows)

    # Process one class at a time so components are only matched with their own class.
    for class_name in expected_df["class"].unique():
        exp_cls = expected_df[expected_df["class"] == class_name].copy()
        det_cls = detected_df[detected_df["class"] == class_name].copy()

        exp_points = exp_cls[["x", "y"]].values
        det_points = det_cls[["x", "y"]].values

        if len(det_cls) == 0:
            # If this class has no detections, all expected positions are missing.
            for _, expected_row in exp_cls.iterrows():
                validation_rows.append(_build_missing_row(expected_row))
            continue

        # Distance matrix between each expected center and each detected center.
        dist_matrix = np.linalg.norm(exp_points[:, None, :] - det_points[None, :, :], axis=2)

        # Nearest valid one-to-one assignment. Pairs farther than max_dist_px are ignored.
        assignments, assigned_exp, assigned_det = _assign_nearest_valid_pairs(dist_matrix, max_dist_px)

        for exp_idx, det_idx, distance in assignments:
            expected_row = exp_cls.iloc[exp_idx]
            detected_row = det_cls.iloc[det_idx]

            validation_rows.append(_build_validation_row(expected_row, detected_row, distance, "OK"))

        for exp_idx, expected_row in exp_cls.reset_index(drop=True).iterrows():
            if exp_idx in assigned_exp:
                continue

            # Avoid duplicating rows that were already added by far assignments.
            already_added = any(
                (row["class"] == expected_row["class"]) and (row["position_id"] == expected_row["position_id"])
                for row in validation_rows
            )

            if not already_added:
                validation_rows.append(_build_missing_row(expected_row))

        for det_idx, detected_row in det_cls.reset_index(drop=True).iterrows():
            if det_idx in assigned_det:
                continue

            # Minimum distance from this detection to any expected position of the same class.
            min_dist = np.min(
                np.linalg.norm(
                    exp_points - np.array([detected_row["x"], detected_row["y"]]),
                    axis=1,
                )
            )

            extra_rows.append(
                {
                    "class_id": detected_row.get("class_id", None),
                    "class": detected_row["class"],
                    "detected_x": detected_row["x"],
                    "detected_y": detected_row["y"],
                    "confidence": detected_row["confidence"],
                    "min_distance_to_expected_px": min_dist,
                    "status": "EXTRA_OR_WRONG_POSITION",
                }
            )

    validation_df = pd.DataFrame(validation_rows)
    extras_df = pd.DataFrame(extra_rows)

    validation_df = validation_df.sort_values(by=["class", "position_id"]).reset_index(drop=True)

    return validation_df, extras_df


def _load_image_for_plot(image):
    """Return a BGR image from either an existing image array or an image path."""
    if isinstance(image, (str, bytes, os.PathLike)):
        img_bgr = cv2.imread(str(image))
    else:
        img_bgr = image

    if img_bgr is None:
        raise ValueError(f"Could not read image: {image}")

    return img_bgr


def plot_only_errors(image, validation_df, extras_df=None):
    """
    Show only geometric errors.

    MISSING marks expected positions without a component.
    EXTRA_OR_WRONG_POSITION marks extra or incorrectly placed detections.
    Correct components are not shown.
    """
    img_bgr = _load_image_for_plot(image)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(14, 10))
    plt.imshow(img_rgb)

    missing_df = validation_df[validation_df["status"] == "MISSING"].copy()

    if not missing_df.empty:
        plt.scatter(
            missing_df["expected_x"],
            missing_df["expected_y"],
            s=220,
            marker="o",
            facecolors="none",
            edgecolors="red",
            linewidths=3,
            label="MISSING",
        )

        for _, row in missing_df.iterrows():
            plt.text(
                row["expected_x"],
                row["expected_y"] - 12,
                f"{row['class']}-{int(row['position_id'])}",
                color="red",
                fontsize=9,
                ha="center",
                va="bottom",
                fontweight="bold",
            )
            plt.text(
                row["expected_x"],
                row["expected_y"] + 14,
                "MISSING",
                color="red",
                fontsize=9,
                ha="center",
                va="top",
                fontweight="bold",
            )

    if extras_df is not None and not extras_df.empty:
        plt.scatter(
            extras_df["detected_x"],
            extras_df["detected_y"],
            s=220,
            marker="x",
            color="orange",
            linewidths=3,
            label="EXTRA / WRONG",
        )

        for _, row in extras_df.iterrows():
            plt.text(
                row["detected_x"],
                row["detected_y"] - 12,
                f"{row['class']}",
                color="orange",
                fontsize=9,
                ha="center",
                va="bottom",
                fontweight="bold",
            )
            plt.text(
                row["detected_x"],
                row["detected_y"] + 14,
                "EXTRA/WRONG",
                color="orange",
                fontsize=9,
                ha="center",
                va="top",
                fontweight="bold",
            )

    plt.title("Debug: Geometric validation errors")
    plt.axis("off")
    plt.legend(loc="upper right")
    plt.show()


def build_error_list(validation_df, extras_df=None):
    """Build a table with errors only."""
    error_rows = []

    missing_df = validation_df[validation_df["status"] == "MISSING"].copy()

    for _, row in missing_df.iterrows():
        error_rows.append(
            {
                "error_type": "MISSING",
                "class": row["class"],
                "position_id": row["position_id"],
                "row": row.get("row", np.nan),
                "col": row.get("col", np.nan),
                "expected_x": row["expected_x"],
                "expected_y": row["expected_y"],
                "detected_x": row.get("detected_x", np.nan),
                "detected_y": row.get("detected_y", np.nan),
                "distance_px": row.get("distance_px", np.nan),
                "confidence": row.get("confidence", np.nan),
                "description": f"Missing {row['class']} at expected position {int(row['position_id'])}",
            }
        )

    if extras_df is not None and not extras_df.empty:
        for _, row in extras_df.iterrows():
            error_rows.append(
                {
                    "error_type": "EXTRA_OR_WRONG_POSITION",
                    "class": row["class"],
                    "position_id": np.nan,
                    "row": np.nan,
                    "col": np.nan,
                    "expected_x": np.nan,
                    "expected_y": np.nan,
                    "detected_x": row["detected_x"],
                    "detected_y": row["detected_y"],
                    "distance_px": row.get("min_distance_to_expected_px", np.nan),
                    "confidence": row.get("confidence", np.nan),
                    "description": f"{row['class']} is extra or incorrectly positioned",
                }
            )

    errors_df = pd.DataFrame(error_rows)

    if not errors_df.empty:
        errors_df = errors_df.sort_values(by=["error_type", "class"], na_position="last").reset_index(drop=True)

    return errors_df


def print_error_list(errors_df):
    """Print errors in a readable format."""
    if errors_df.empty:
        print("No errors were detected.")
        return

    print("Detected errors:\n")

    for index, (_, row) in enumerate(errors_df.iterrows(), start=1):
        if row["error_type"] == "MISSING":
            print(
                f"{index}. MISSING | Class: {row['class']} | "
                f"Expected position: {int(row['position_id'])} | "
                f"Expected center: ({row['expected_x']:.1f}, {row['expected_y']:.1f})"
            )
        else:
            print(
                f"{index}. EXTRA_OR_WRONG_POSITION | Class: {row['class']} | "
                f"Detected center: ({row['detected_x']:.1f}, {row['detected_y']:.1f}) | "
                f"Minimum distance to expected: {row['distance_px']:.1f}px"
            )


def summarize_validation(validation_df, extras_df):
    """Build the global image status and counters."""
    num_missing = (validation_df["status"] == "MISSING").sum()
    num_ok = (validation_df["status"] == "OK").sum()
    num_extras = len(extras_df)

    image_status = "OK" if num_missing == 0 and num_extras == 0 else "NO_CONFORME"

    return {
        "ok": int(num_ok),
        "missing": int(num_missing),
        "extra_or_wrong_position": int(num_extras),
        "image_status": image_status,
    }


def load_yolo_model(model_path):
    """Load a YOLO model from disk."""
    from ultralytics import YOLO

    return YOLO(model_path)


def run_geometric_validation(
    expected_csv_path,
    model_path,
    image,
    conf_threshold=0.25,
    imgsz=960,
    max_dist_px=100,
    show_detection_plot=True,
    show_error_plot=True,
    verbose=False,
):
    """Run the full geometric validation workflow for one image."""
    expected_df = pd.read_csv(expected_csv_path)
    model = load_yolo_model(model_path)

    if verbose:
        print("Expected centers loaded:")
        print(expected_df.head())

        print("\nModel classes:")
        print(model.names)

    detected_df = get_yolo_detections(
        model=model,
        image=image,
        conf_threshold=conf_threshold,
        imgsz=imgsz,
        show_plot=show_detection_plot,
    )

    if verbose:
        print("YOLO detections:")
        print(detected_df)

    validation_df, extras_df = validate_geometry(
        expected_df=expected_df,
        detected_df=detected_df,
        max_dist_px=max_dist_px,
    )

    if verbose:
        print("Validation result for each expected position:")
        print(validation_df)

        print("Extra or incorrectly positioned detections:")
        print(extras_df)

    summary = summarize_validation(validation_df, extras_df)

    if verbose:
        print("\nSummary:")
        print("OK:", summary["ok"])
        print("MISSING:", summary["missing"])
        print("EXTRA_OR_WRONG_POSITION:", summary["extra_or_wrong_position"])
        print("Global status:", summary["image_status"])

    if show_error_plot:
        plot_only_errors(
            image=image,
            validation_df=validation_df,
            extras_df=extras_df,
        )

    errors_df = build_error_list(validation_df, extras_df)

    return {
        "expected_df": expected_df,
        "detected_df": detected_df,
        "validation_df": validation_df,
        "extras_df": extras_df,
        "errors_df": errors_df,
        "summary": summary,
    }
