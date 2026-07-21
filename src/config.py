
"""
Centralized configuration for the VisionInspect pipeline.
Defines sensitivity presets for inspection.
"""
from dataclasses import dataclass
from typing import Tuple

# --- Sensitivity Levels ---
class Sensitivity:
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

# --- Configuration Dataclasses ---
@dataclass(frozen=True)
class ThresholdConfig:
    """Parameters for the thresholding stage."""
    # For HIGH sensitivity, we might rely more on morphology and area filtering,
    # so a lower initial threshold can be used to capture more.
    # We will use Otsu, so this manual value is a fallback or for comparison.
    manual_threshold_value: int

@dataclass(frozen=True)
class MorphologyConfig:
    """Parameters for the morphological operations stage."""
    open_kernel_size: Tuple[int, int]
    close_kernel_size: Tuple[int, int]

@dataclass(frozen=True)
class AnalysisConfig:
    """Parameters for the defect analysis stage."""
    min_area: int
    connectivity: int = 8

@dataclass(frozen=True)
class InspectionConfig:
    """A complete configuration preset for the pipeline."""
    threshold: ThresholdConfig
    morphology: MorphologyConfig
    analysis: AnalysisConfig

# --- Presets ---

# HIGH: Designed to detect very small changes, like thin PCB traces.
# - Low manual threshold to capture faint differences.
# - Smaller morphology kernels to avoid removing thin lines.
# - Very low min_area to ensure tiny components are not filtered out.
HIGH_SENSITIVITY_CONFIG = InspectionConfig(
    threshold=ThresholdConfig(manual_threshold_value=15),
    morphology=MorphologyConfig(open_kernel_size=(3, 3), close_kernel_size=(3, 3)),
    analysis=AnalysisConfig(min_area=20),
)

# MEDIUM: A balanced default for general-purpose use.
MEDIUM_SENSITIVITY_CONFIG = InspectionConfig(
    threshold=ThresholdConfig(manual_threshold_value=30),
    morphology=MorphologyConfig(open_kernel_size=(7, 7), close_kernel_size=(7, 7)),
    analysis=AnalysisConfig(min_area=100),
)

# LOW: Designed to find only large, significant defects and ignore minor noise.
# - High manual threshold to ignore subtle differences.
# - Larger morphology kernels to aggressively remove noise.
# - High min_area to filter out all but the most significant blobs.
LOW_SENSITIVITY_CONFIG = InspectionConfig(
    threshold=ThresholdConfig(manual_threshold_value=50),
    morphology=MorphologyConfig(open_kernel_size=(11, 11), close_kernel_size=(11, 11)),
    analysis=AnalysisConfig(min_area=500),
)

# --- Global Configuration Map ---
CONFIG_MAP = {
    Sensitivity.HIGH: HIGH_SENSITIVITY_CONFIG,
    Sensitivity.MEDIUM: MEDIUM_SENSITIVITY_CONFIG,
    Sensitivity.LOW: LOW_SENSITIVITY_CONFIG,
}
