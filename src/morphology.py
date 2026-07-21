
"""
Module for morphological operations on binary images.
"""
from typing import Tuple, Optional
import cv2
import numpy as np

class KernelShape:
    RECTANGLE = "rect"
    ELLIPSE = "ellipse"

def create_kernel(shape: str = KernelShape.RECTANGLE, size: Tuple[int, int] = (5, 5)) -> np.ndarray:
    """
    Creates a structuring element (kernel) for morphological operations.

    Args:
        shape: The shape of the kernel ("rect" or "ellipse").
        size: The (width, height) of the kernel. Must be odd numbers.

    Returns:
        The structuring element as a NumPy array.
    """
    if not (size[0] % 2 == 1 and size[1] % 2 == 1):
        raise ValueError(f"Kernel dimensions must be odd, but got {size}.")

    if shape == KernelShape.RECTANGLE:
        return cv2.getStructuringElement(cv2.MORPH_RECT, size)
    elif shape == KernelShape.ELLIPSE:
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, size)
    else:
        raise ValueError(f"Unknown kernel shape: {shape}")

def erode(image: np.ndarray, kernel: np.ndarray, iterations: int = 1) -> np.ndarray:
    """
    Performs erosion on a binary image.

    Args:
        image: The input binary image.
        kernel: The structuring element.
        iterations: The number of times to apply the operation.

    Returns:
        The eroded image.
    """
    return cv2.erode(image, kernel, iterations=iterations)

def dilate(image: np.ndarray, kernel: np.ndarray, iterations: int = 1) -> np.ndarray:
    """
    Performs dilation on a binary image.

    Args:
        image: The input binary image.
        kernel: The structuring element.
        iterations: The number of times to apply the operation.

    Returns:
        The dilated image.
    """
    return cv2.dilate(image, kernel, iterations=iterations)

def opening(image: np.ndarray, kernel: np.ndarray, iterations: int = 1) -> np.ndarray:
    """
    Performs an opening operation (erosion followed by dilation).
    Useful for removing small noise objects.

    Args:
        image: The input binary image.
        kernel: The structuring element.
        iterations: The number of times to apply the operation.

    Returns:
        The opened image.
    """
    return cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel, iterations=iterations)

def closing(image: np.ndarray, kernel: np.ndarray, iterations: int = 1) -> np.ndarray:
    """
    Performs a closing operation (dilation followed by erosion).
    Useful for filling small holes in objects.

    Args:
        image: The input binary image.
        kernel: The structuring element.
        iterations: The number of times to apply the operation.

    Returns:
        The closed image.
    """
    return cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel, iterations=iterations)
