
"""
Module for creating polished, professional visualizations for the VisionInspect pipeline.
"""
from typing import List, Dict, Any, Tuple
import cv2
import numpy as np

from src.types import Defect

# --- Color Palette ---
class Palette:
    WHITE = (255, 255, 255)
    BLACK = (0, 0, 0)
    GRAY = (128, 128, 128)
    RED = (52, 48, 235)       # A slightly deeper red
    GREEN = (87, 201, 103)    # A slightly softer green
    YELLOW = (25, 225, 255)   # A vibrant yellow

# --- Typography ---
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE_LABEL = 0.6
FONT_SCALE_PANEL = 0.8
FONT_THICKNESS = 1

def _resize_and_convert_to_bgr(image: np.ndarray, target_shape: tuple) -> np.ndarray:
    """Resizes an image and ensures it is in BGR format."""
    h, w = target_shape[:2]
    # If image is grayscale, convert to BGR
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    # Resize
    return cv2.resize(image, (w, h))

def _draw_panel(
    image: np.ndarray,
    text_lines: List[str],
    origin: Tuple[int, int],
    bg_color: Tuple[int, int, int],
) -> np.ndarray:
    """Helper to draw a text panel with a background."""
    x, y = origin
    line_height = cv2.getTextSize("T", FONT, FONT_SCALE_PANEL, FONT_THICKNESS)[0][1] + 15

    max_width = 0
    for line in text_lines:
        text_size = cv2.getTextSize(line, FONT, FONT_SCALE_PANEL, FONT_THICKNESS)[0]
        if text_size[0] > max_width:
            max_width = text_size[0]

    panel_w = max_width + 30
    panel_h = len(text_lines) * line_height + 15

    # Draw filled background rectangle
    cv2.rectangle(image, (x, y), (x + panel_w, y + panel_h), bg_color, -1)
    # Draw border
    cv2.rectangle(image, (x, y), (x + panel_w, y + panel_h), Palette.WHITE, 1)

    # Draw text lines
    for i, line in enumerate(text_lines):
        text_y = y + (i + 1) * line_height - 5
        cv2.putText(image, line, (x + 15, text_y), FONT, FONT_SCALE_PANEL,
                    Palette.WHITE, FONT_THICKNESS, cv2.LINE_AA)

    return image

def draw_status_panel(
    image: np.ndarray, status: str, defect_count: int
) -> np.ndarray:
    """Draws a professional status panel."""
    bg_color = Palette.GREEN if status == "PASS" else Palette.RED
    lines = [
        "Inspection Result",
        f"Status: {status}",
        f"Defects: {defect_count}"
    ]
    return _draw_panel(image, lines, (20, 20), bg_color)

def draw_summary_panel(
    image: np.ndarray, sensitivity: str, processing_time: float
) -> np.ndarray:
    """Draws a summary information panel."""
    lines = [
        f"Sensitivity : {sensitivity.upper()}",
        f"Processing  : {processing_time:.2f} ms",
    ]
    # Place it below the status panel
    return _draw_panel(image, lines, (20, 150), Palette.GRAY)

def _draw_defect_label(
    image: np.ndarray, text1: str, text2: str, pos: Tuple[int, int]
):
    """Draws a compact, two-line defect label with a background."""
    (w1, h1), _ = cv2.getTextSize(text1, FONT, FONT_SCALE_LABEL, FONT_THICKNESS)
    (w2, h2), _ = cv2.getTextSize(text2, FONT, FONT_SCALE_LABEL, FONT_THICKNESS)
    max_w = max(w1, w2)

    box_w = max_w + 10
    box_h = h1 + h2 + 15

    x, y = pos

    # Ensure label is within image bounds
    if x + box_w > image.shape[1]: x = image.shape[1] - box_w
    if y - box_h < 0: y = box_h
    if x < 0: x = 0
    if y > image.shape[0]: y = image.shape[0]

    # Draw filled background
    cv2.rectangle(image, (x, y - box_h), (x + box_w, y), (40, 40, 40), -1)

    # Draw text
    cv2.putText(image, text1, (x + 5, y - h2 - 8), FONT, FONT_SCALE_LABEL,
                Palette.WHITE, FONT_THICKNESS, cv2.LINE_AA)
    cv2.putText(image, text2, (x + 5, y - 5), FONT, FONT_SCALE_LABEL,
                Palette.WHITE, FONT_THICKNESS, cv2.LINE_AA)

def draw_final_results(
    image: np.ndarray,
    accepted_defects: List[Defect],
    rejected_components: List[Dict[str, Any]],
    status: str,
    sensitivity: str,
    processing_time: float
) -> np.ndarray:
    """Draws the complete, polished final visualization."""
    output_image = image.copy()

    # Draw panels first, so they are in the background
    output_image = draw_status_panel(output_image, status, len(accepted_defects))
    output_image = draw_summary_panel(output_image, sensitivity, processing_time)

    # --- Draw Rejected Components ---
    for item in rejected_components:
        comp = item["component"]
        x, y, w, h = comp.bounding_box
        cv2.rectangle(output_image, (x, y), (x + w, y + h), Palette.YELLOW, 1)

    # --- Smart Label Placement for Accepted Defects ---
    label_positions = []
    for i, defect in enumerate(accepted_defects):
        x, y, w, h = defect.bounding_box
        cx, cy = defect.centroid

        # Draw bounding box (thin red)
        cv2.rectangle(output_image, (x, y), (x + w, y + h), Palette.RED, 2)
        # Draw centroid crosshair
        cv2.drawMarker(output_image, (cx, cy), Palette.RED, markerType=cv2.MARKER_CROSS,
                       markerSize=12, thickness=2)

        # --- Simple smart label placement ---
        # Prefer top-left outside the box
        label_pos = (x, y - 10)

        # Simple collision check: if it overlaps with previous labels, move it
        for placed_pos in label_positions:
            dist_sq = (label_pos[0] - placed_pos[0])**2 + (label_pos[1] - placed_pos[1])**2
            if dist_sq < 60**2: # If too close to another label
                label_pos = (x + w + 10, y + h // 2) # Move to the right
                break

        label_positions.append(label_pos)

        _draw_defect_label(
            output_image,
            f"#{i + 1}",
            f"{defect.area} px",
            label_pos
        )

    return output_image


def create_pipeline_overview(
    images: Dict[str, np.ndarray], target_shape: tuple
) -> np.ndarray:
    """Creates a polished 3x2 montage of the key pipeline stages."""
    h, w = target_shape[:2]
    padding = 10
    title_h = 60 # Fixed height for the title area
    cell_h, cell_w = h + title_h, w

    # Create a black canvas
    canvas_h = (cell_h + padding) * 2 - padding
    canvas_w = (cell_w + padding) * 3 - padding
    montage = np.full((canvas_h, canvas_w, 3), Palette.BLACK, dtype=np.uint8)

    positions = {
        "Reference": (0, 0), "Test": (0, 1), "Aligned": (0, 2),
        "Difference": (1, 0), "Valid ROI Mask": (1, 1), "Clean Mask": (1, 2)
    }

    for name, (row, col) in positions.items():
        img = images.get(name)
        if img is None: continue

        resized_img = _resize_and_convert_to_bgr(img, (h, w))

        # Create a cell and place the image at the top
        cell = np.full((cell_h, cell_w, 3), Palette.BLACK, dtype=np.uint8)
        cell[0:h, 0:w] = resized_img

        # Add title to the bottom of the cell
        text_size, _ = cv2.getTextSize(name, FONT, 1.2, 2)
        text_x = (cell_w - text_size[0]) // 2
        text_y = h + (title_h + text_size[1]) // 2
        cv2.putText(cell, name, (text_x, text_y), FONT, 1.2, Palette.WHITE, 2, cv2.LINE_AA)

        # Place the cell onto the main canvas
        y_start = row * (cell_h + padding)
        x_start = col * (cell_w + padding)
        montage[y_start : y_start+cell_h, x_start : x_start+cell_w] = cell

    return montage
