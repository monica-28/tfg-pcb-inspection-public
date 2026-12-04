"""Busca fiduciales en las esquinas de una imagen Gerber renderizada."""

import argparse

import cv2
import matplotlib.pyplot as plt


def get_corner_rois(image, roi_frac=0.15):
    """Devuelve ROIs en las cuatro esquinas de la imagen."""
    h, w = image.shape[:2]
    roi_w = int(w * roi_frac)
    roi_h = int(h * roi_frac)

    return {
        "TL": (0, 0, roi_w, roi_h),
        "TR": (w - roi_w, 0, w, roi_h),
        "BL": (0, h - roi_h, roi_w, h),
        "BR": (w - roi_w, h - roi_h, w, h),
    }


def find_smallest_of_two_main_blobs(roi_bgr, min_area=5):
    """
    Detecta blobs en la ROI, se queda con los 2 blobs principales
    y devuelve el centro del mas pequeno de esos 2.
    """
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    blobs = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area >= min_area:
            blobs.append((area, contour))

    if len(blobs) < 2:
        return None, binary

    blobs_sorted = sorted(blobs, key=lambda blob: blob[0], reverse=True)
    _, selected_contour = min(blobs_sorted[:2], key=lambda blob: blob[0])

    moments = cv2.moments(selected_contour)
    if moments["m00"] == 0:
        return None, binary

    center_x = int(moments["m10"] / moments["m00"])
    center_y = int(moments["m01"] / moments["m00"])

    return (center_x, center_y), binary


def detect_smallest_blobs_in_corners(image_path, roi_frac=0.15, min_area=5, show=True):
    """Detecta el blob fiducial esperado en cada esquina de la imagen."""
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {image_path}")

    rois = get_corner_rois(image, roi_frac=roi_frac)
    results = {}
    vis = image.copy()

    for name, (x1, y1, x2, y2) in rois.items():
        roi = image[y1:y2, x1:x2]
        center_local, _ = find_smallest_of_two_main_blobs(roi, min_area=min_area)

        if center_local is not None:
            cx_local, cy_local = center_local
            cx_global = x1 + cx_local
            cy_global = y1 + cy_local
            results[name] = (cx_global, cy_global)

            cv2.circle(vis, (cx_global, cy_global), 6, (0, 0, 255), -1)
            cv2.putText(
                vis,
                name,
                (cx_global + 5, cy_global - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )
        else:
            results[name] = None

        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)

    print("Centros detectados:")
    for corner, center in results.items():
        print(f"{corner}: {center}")

    if show:
        vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        plt.figure(figsize=(10, 10))
        plt.imshow(vis_rgb)
        plt.title("Resultado")
        plt.axis("off")
        plt.show()

    return results


def build_parser():
    parser = argparse.ArgumentParser(description="Busca fiduciales en las esquinas de una imagen Gerber.")
    parser.add_argument("--image-path", required=True, help="Ruta a la imagen Gerber renderizada.")
    parser.add_argument("--roi-frac", type=float, default=0.10, help="Fraccion de cada esquina usada como ROI.")
    parser.add_argument("--min-area", type=float, default=1, help="Area minima de blob.")
    parser.add_argument("--no-show", action="store_true", help="No mostrar la visualizacion con matplotlib.")
    return parser


def main():
    args = build_parser().parse_args()
    detect_smallest_blobs_in_corners(
        image_path=args.image_path,
        roi_frac=args.roi_frac,
        min_area=args.min_area,
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()
