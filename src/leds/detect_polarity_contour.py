"LED polarity detection using contour analysis."

import numpy as np
import cv2

from .preprocess import load_and_binarize_image

def detect_contours(binary_img, max_n=2):
    """
    Detects external contours in a binarized image.

    Args:
        binary_img (ndarray): Binarized image (255 black background, 0 objects)
        max_n (int): Maximum number of contours to return (default 2)

    Returns:
        contours (list): List of the largest contours
    """
    contours, _ = cv2.findContours(binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:max_n]
    return contours

def find_longest_leg(contours):
    """
    Finds the longest contour (LED leg) within a list of contours.

    Args:
        contours (list): List of contours (np.ndarray)

    Returns:
        longest_leg (ndarray): Contour corresponding to the longest leg
    """
    longest_leg = None
    max_length = 0

    for cnt in contours:
        ys = cnt[:, 0, 1]  # Y coordinates of all contour points
        min_y = np.min(ys)
        max_y = np.max(ys)
        length = max_y - min_y  # Vertical length of the contour

        if length > max_length:
            max_length = length
            longest_leg = cnt

    return longest_leg


def check_anode_on_right(contours):
    """
    Determines whether the longest leg (anode) is on the right relative to the other one.

    Args:
        contours (list): List of 2 contours corresponding to the LED legs

    Returns:
        tuple: (polarity_right, longest_leg). polarity_right is True if the anode
               is on the right and False if it is on the left.
    """
    if len(contours) != 2:
        return None, None

    coords = []
    for cnt in contours:
        ys = cnt[:, 0, 1]
        xs = cnt[:, 0, 0]
        min_y = np.min(ys)
        max_y = np.max(ys)
        mean_x = np.mean(xs)  # Mean horizontal position
        coords.append((mean_x, min_y, max_y, cnt))

    # Sort from left to right according to the mean X coordinate
    coords.sort()

    left_x, left_top, left_bottom, left_cnt = coords[0]
    right_x, right_top, right_bottom, right_cnt = coords[1]

    left_length = left_bottom - left_top
    right_length = right_bottom - right_top

    # Return polarity (True if the longest leg is on the right)
    if right_length > left_length:
        return True, right_cnt
    return False, left_cnt


def analyze_polarity_contour(file_name, file_path):
    """
    Full pipeline: loads the image, binarizes it, detects contours, and finds the
    LED polarity by comparing the contours.

    Args:
        file_name (str): File name (ex: "img1.jpg")
        file_path (str): Path to the folder containing the image

    Returns:
        tuple: (polarity_right, longest_leg). polarity_right is True if the anode
               is on the right and False if it is on the left.
    """
    # 1. Load the image in grayscale and binarize it
    binary_img = load_and_binarize_image(file_name, file_path)

    # 2. Extract the 2 largest contours
    contours = detect_contours(binary_img)

    # 3. Check polarity and select the longest leg
    polarity_right, longest_leg = check_anode_on_right(contours)

    return polarity_right, longest_leg


def is_led_polarity_correct(file_name, file_path, expected_anode_on_right=True):
    """
    Checks whether the detected LED polarity matches the expected orientation.

    Args:
        file_name (str): File name (ex: "img1.jpg")
        file_path (str): Path to the folder containing the image
        expected_anode_on_right (bool): Expected anode position.

    Returns:
        bool: True if the detected polarity is correct, False otherwise.
    """
    polarity_right, _ = analyze_polarity_contour(file_name, file_path)
    if polarity_right is None:
        return False

    return polarity_right == expected_anode_on_right
