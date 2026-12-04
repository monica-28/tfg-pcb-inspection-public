"""Detect white blobs near the corners of a YOLO-detected box."""

import cv2
import matplotlib.pyplot as plt
import numpy as np


def _empty_detection(image):
    return {
        "box": None,
        "points": {},
        "points_list": [None, None, None, None],
        "image_debug": image.copy(),
    }


def detect_corner_blobs_from_model(
    image,
    model,
    conf=0.5,
    roi_frac_w=0.1,
    roi_frac_h=0.1,
    min_area=20,
    max_area=1000,
    show=True,
    verbose=False,
):
    """
    Detect one box with YOLO and find the nearest white blob to each corner.

    Returns:
        dict with `box`, `points`, `points_list`, and `image_debug`.
    """
    img_h, img_w = image.shape[:2]

    results = model(image, conf=conf, verbose=False)
    result = results[0]

    if result.boxes is None or len(result.boxes) == 0:
        if verbose:
            print("No box was detected.")
        return _empty_detection(image)

    boxes = result.boxes.xyxy.cpu().numpy()
    confidences = result.boxes.conf.cpu().numpy()

    best_idx = np.argmax(confidences)
    x1, y1, x2, y2 = boxes[best_idx].astype(int)

    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(img_w - 1, x2)
    y2 = min(img_h - 1, y2)

    box_w = x2 - x1
    box_h = y2 - y1
    if box_w <= 0 or box_h <= 0:
        if verbose:
            print("Invalid box.")
        return _empty_detection(image)

    corners = {
        "TL": (x1, y1),
        "TR": (x2, y1),
        "BL": (x1, y2),
        "BR": (x2, y2),
    }

    roi_w = max(10, int(box_w * roi_frac_w))
    roi_h = max(10, int(box_h * roi_frac_h))
    half_w = roi_w // 2
    half_h = roi_h // 2

    rois = {}
    for name, (cx, cy) in corners.items():
        rx1 = max(0, cx - half_w)
        ry1 = max(0, cy - half_h)
        rx2 = min(img_w, cx + half_w)
        ry2 = min(img_h, cy + half_h)
        rois[name] = (rx1, ry1, rx2 - rx1, ry2 - ry1)

    params = cv2.SimpleBlobDetector_Params()
    params.filterByColor = True
    params.blobColor = 255
    params.filterByArea = True
    params.minArea = min_area
    params.maxArea = max_area
    params.filterByCircularity = True
    params.minCircularity = 0.5
    params.filterByConvexity = True
    params.minConvexity = 0.6
    params.filterByInertia = True
    params.minInertiaRatio = 0.1

    detector = cv2.SimpleBlobDetector_create(params)
    debug_img = image.copy()
    selected_points = {}

    cv2.rectangle(debug_img, (x1, y1), (x2, y2), (255, 255, 0), 2)
    cv2.putText(debug_img, "BOX", (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    for name, (cx, cy) in corners.items():
        cv2.circle(debug_img, (cx, cy), 5, (0, 255, 255), -1)
        cv2.putText(debug_img, name, (cx + 8, cy + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    full_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, full_binary = cv2.threshold(full_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    full_binary = cv2.GaussianBlur(full_binary, (5, 5), 0)

    if show:
        plt.figure(figsize=(5, 4))
        plt.imshow(full_binary)
        plt.title("Debug: Fiducial binary image")
        plt.axis("off")
        plt.show()

    for name, (rx, ry, rw, rh) in rois.items():
        roi = image[ry:ry + rh, rx:rx + rw]
        binary = full_binary[ry:ry + rh, rx:rx + rw]

        if roi.size == 0:
            if verbose:
                print(f"ROI {name} is empty.")
            selected_points[name] = None
            continue

        keypoints = detector.detect(binary)

        cv2.rectangle(debug_img, (rx, ry), (rx + rw, ry + rh), (0, 255, 0), 2)
        cv2.putText(debug_img, f"ROI {name}", (rx, max(20, ry - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

        roi_display = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
        for keypoint in keypoints:
            bx, by = keypoint.pt
            cv2.circle(roi_display, (int(bx), int(by)), int(keypoint.size / 2), (255, 0, 0), 2)
            cv2.circle(roi_display, (int(bx), int(by)), 2, (0, 255, 255), -1)

        if len(keypoints) == 0:
            if verbose:
                print(f"No blobs were detected in ROI {name}.")
            selected_points[name] = None
        else:
            target_x, target_y = corners[name]
            best_keypoint = None
            best_dist = float("inf")

            for keypoint in keypoints:
                bx_roi, by_roi = keypoint.pt
                bx_img = rx + bx_roi
                by_img = ry + by_roi
                dist = np.hypot(bx_img - target_x, by_img - target_y)

                if dist < best_dist:
                    best_dist = dist
                    best_keypoint = keypoint

            bx_roi, by_roi = best_keypoint.pt
            bx_img = int(rx + bx_roi)
            by_img = int(ry + by_roi)
            radius = int(best_keypoint.size / 2)

            selected_points[name] = (bx_img, by_img)

            cv2.circle(debug_img, (bx_img, by_img), max(radius, 6), (0, 0, 255), 2)
            cv2.circle(debug_img, (bx_img, by_img), 3, (255, 0, 0), -1)
            cv2.putText(debug_img, name, (bx_img + 8, by_img - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            cv2.circle(roi_display, (int(bx_roi), int(by_roi)), max(radius, 6), (0, 0, 255), 2)
            cv2.putText(roi_display, "sel", (int(bx_roi) + 5, int(by_roi) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

            if verbose:
                print(f"ROI {name}: selected blob at ({bx_img}, {by_img}), dist={best_dist:.2f}")

        if show:
            plt.figure(figsize=(5, 4))
            plt.imshow(cv2.cvtColor(roi_display, cv2.COLOR_BGR2RGB))
            plt.title(f"Debug: Fiducial ROI {name}")
            plt.axis("off")
            plt.show()

    if show:
        plt.figure(figsize=(12, 10))
        plt.imshow(cv2.cvtColor(debug_img, cv2.COLOR_BGR2RGB))
        plt.title("Debug: Fiducial box, corner ROIs, and selected blobs")
        plt.axis("off")
        plt.show()

    points_list = [
        selected_points.get("TL"),
        selected_points.get("TR"),
        selected_points.get("BL"),
        selected_points.get("BR"),
    ]

    return {
        "box": (x1, y1, x2, y2),
        "points": selected_points,
        "points_list": points_list,
        "image_debug": debug_img,
    }
