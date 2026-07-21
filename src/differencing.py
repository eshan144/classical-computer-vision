
"""
Module for image differencing algorithms.
"""
import cv2
import numpy as np

def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Converts a BGR image to grayscale."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

def absolute_difference(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    """
    Computes the per-element absolute difference between two arrays.
    """
    if img1.shape != img2.shape:
        raise ValueError("Input images must have the same dimensions for differencing.")
    return cv2.absdiff(img1, img2)

def apply_roi_mask(difference_image: np.ndarray, roi_mask: np.ndarray) -> np.ndarray:
    """
    Applies a valid ROI mask to a difference image, setting all pixels
    outside the ROI to zero.
    """
    if difference_image.shape != roi_mask.shape:
        raise ValueError("Difference image and ROI mask must have the same dimensions.")

    # Use bitwise_and for an efficient masking operation
    return cv2.bitwise_and(difference_image, difference_image, mask=roi_mask)
