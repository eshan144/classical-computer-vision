
"""
Shared data types used across the VisionInspect project.
"""
from typing import NamedTuple, Tuple
from pathlib import Path
import cv2
import numpy as np

class Defect(NamedTuple):
    # ... (class is unchanged)
    id: int
    area: int
    centroid: Tuple[int, int]
    bounding_box: Tuple[int, int, int, int]

class ImageLoader:
    """Handles loading and validation of an image from a given path."""
    def __init__(self, image_path: Path):
        self.image_path = image_path
        self.image = self._load_image()
        self._validate_image()

    def _load_image(self) -> np.ndarray:
        if not self.image_path.exists():
            raise FileNotFoundError(f"Image not found at {self.image_path}")
        return cv2.imread(str(self.image_path))

    def _validate_image(self):
        if self.image is None:
            raise IOError(f"Failed to load image from {self.image_path}")

    def get_properties(self) -> Tuple[int, int, int]:
        height, width = self.image.shape[:2]
        channels = self.image.shape[2] if len(self.image.shape) == 3 else 1
        return height, width, channels
