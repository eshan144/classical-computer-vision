
"""
Module for image thresholding algorithms.
"""
from typing import Tuple
import cv2
import numpy as np

def _validate_grayscale(image: np.ndarray):
    """Raises a ValueError if the image is not single-channel."""
    if len(image.shape) != 2:
        raise ValueError("Input image must be grayscale (single-channel).")

def otsu_threshold(image: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Applies Otsu's automatic thresholding to a grayscale image.

    Args:
        image: The input grayscale image.

    Returns:
        A tuple containing:
        - The binary thresholded image.
        - The threshold value that was automatically determined by Otsu's method.
    """
    _validate_grayscale(image)
    # The first return value is the computed threshold
    optimal_thresh_val, thresh = cv2.threshold(
        image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return thresh, optimal_thresh_val
