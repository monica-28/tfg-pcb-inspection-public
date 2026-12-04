"""Utilidades generales para trabajar con imagenes."""

from pathlib import Path

import cv2


def read_image(image_path):
    """Carga una imagen desde disco y valida que OpenCV la haya leido correctamente."""
    image_path = Path(image_path)
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"No se pudo cargar la imagen: {image_path}")

    return image


def write_image(image_path, image):
    """Guarda una imagen creando antes la carpeta destino si es necesario."""
    image_path = Path(image_path)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    return cv2.imwrite(str(image_path), image)
