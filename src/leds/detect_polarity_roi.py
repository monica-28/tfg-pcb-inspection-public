"LED polarity detection using region of interest (ROI) analysis."

from .preprocess import load_and_binarize_image

def examine_roi(img, x, y, w, h):
    """
    Examines a region of interest (ROI) inside an image to check whether it contains information.

    Args:
        img (ndarray): Grayscale image.
        x (int): Starting X coordinate of the ROI.
        y (int): Starting Y coordinate of the ROI.
        w (int): ROI width.
        h (int): ROI height.
        show_plot (bool): Whether to display the ROI visually.

    Returns:
        is_valid (bool): True if the ROI contains white pixels (not empty), False if it is empty.
    """
    # Check that the ROI is within the image limits
    if x < 0 or y < 0 or x + w > img.shape[1] or y + h > img.shape[0]:
        raise ValueError("La ROI queda fora dels límits de la imatge.")

    roi = img[y:y+h, x:x+w]

    # Check whether there is information inside the ROI
    if roi.any():
        return True
    else:
        return False

def analyze_polarity_roi(file_name, file_path, roi_coords):
    """
    Full pipeline: loads the image, binarizes it, defines the ROI, and finds the
    polarity depending on whether the ROI is empty or not

    Args:
        file_name (str): File name (ex: "img1.jpg")
        file_path (str): Path to the folder containing the image

    Returns:
        result (bool): True if the ROI is empty, False otherwise
    """
    # 1. Load the image in grayscale and binarize it
    binary_img = load_and_binarize_image(file_name, file_path)

    # 2. Check polarity
    x, y, w, h = roi_coords
    polarity_right = examine_roi(binary_img, x, y, w, h)

    return polarity_right
