"""Utilidades de visualizacion para Colab, notebooks y depuracion local."""

import cv2
import matplotlib.pyplot as plt


def show(img, title="", cmap=None, max_size=1400):
    """Muestra una imagen BGR o en escala de grises manteniendo un tamano maximo."""
    if img is None:
        print(f"[WARN] {title}: imagen None")
        return

    h, w = img.shape[:2]
    scale = min(1.0, max_size / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    plt.figure(figsize=(10, 6))
    plt.title(title)
    plt.axis("off")

    if len(img.shape) == 2:
        plt.imshow(img, cmap=cmap if cmap else "gray")
    else:
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    plt.show()
