"""Preprocesado de imagenes LED: carga, binarizacion y deteccion de contornos."""

import os

import cv2


def load_and_binarize_image(file_name, file_path):
    """
    Loads an image in grayscale and applies inverse Otsu thresholding.

    Args:
        file_name (str): File name (ex: "img1.jpg")
        file_path (str): Path to the folder containing the image

    Returns:
        binary_img (ndarray): Binarized image (inverted)
    """
    full_path = os.path.join(file_path, file_name)
    img = cv2.imread(full_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Image not found: {full_path}")

    _, binary_img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary_img
