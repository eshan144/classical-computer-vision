
"""
Module for connected components analysis to identify and measure defects.
"""
from typing import List, Tuple, Dict, Any
import cv2
import numpy as np

from src.types import Defect
from src.config import AnalysisConfig

class RejectionReason:
    """Enumerates reasons for rejecting a component."""
    MIN_AREA = "Below minimum defect area"
    # Future reasons can be added here, e.g., MAX_AREA, ASPECT_RATIO, etc.

def find_all_components(
    binary_mask: np.ndarray, connectivity: int = 8
) -> List[Defect]:
    """Finds all connected components in a binary mask without any filtering."""
    if len(binary_mask.shape) != 2 or binary_mask.dtype != np.uint8:
        raise ValueError("Input must be a single-channel, 8-bit binary image.")

    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(
        binary_mask, connectivity=connectivity
    )

    components = []
    # Loop starts from 1 to ignore the background label (0)
    for i in range(1, num_labels):
        components.append(Defect(
            id=i,
            area=stats[i, cv2.CC_STAT_AREA],
            centroid=(int(centroids[i][0]), int(centroids[i][1])),
            bounding_box=(
                stats[i, cv2.CC_STAT_LEFT],
                stats[i, cv2.CC_STAT_TOP],
                stats[i, cv2.CC_STAT_WIDTH],
                stats[i, cv2.CC_STAT_HEIGHT],
            ),
        ))
    return components

def filter_defects(
    components: List[Defect], config: AnalysisConfig
) -> Tuple[List[Defect], List[Dict[str, Any]]]:
    """
    Filters a list of components, separating them into accepted defects and rejected components.

    Args:
        components: The raw list of components to filter.
        config: The analysis configuration containing filter criteria.

    Returns:
        A tuple containing:
        - A list of accepted Defect objects.
        - A list of rejected component dictionaries, including the reason.
    """
    accepted = []
    rejected = []

    for component in components:
        # --- Area Filtering ---
        if component.area < config.min_area:
            rejected.append({
                "component": component,
                "reason": RejectionReason.MIN_AREA
            })
            continue

        # --- Add future filtering rules here (e.g., aspect ratio, circularity) ---
        # if not is_circular(component):
        #     rejected.append({"component": component, "reason": "Not circular"})
        #     continue

        # If all checks pass, it's an accepted defect
        accepted.append(component)

    return accepted, rejected
