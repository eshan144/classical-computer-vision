
"""
Module for generating polished text and JSON inspection summary reports.
"""
import datetime
import json
from pathlib import Path
from typing import List, Dict, Any

from src.types import Defect

def _format_line(label: str, value: Any, width: int = 22) -> str:
    """Helper to format a label-value pair."""
    return f"{label:<{width}} : {value}"

def generate_text_report(
    sensitivity_level: str,
    status: str,
    timings: Dict[str, float],
    roi_coverage: float,
    pixels_ignored: int,
    raw_components_count: int,
    masked_components_count: int,
    morph_components_count: int,
    accepted_defects: List[Defect],
    rejected_components: List[Dict[str, Any]],
) -> str:
    """Generates the full, human-readable text inspection report."""
    total_time = sum(timings.values())
    report_lines = [
        "=" * 50,
        "VisionInspect Report".center(50),
        "=" * 50,
        "\n" + "Inspection Result".ljust(22, "-"),
        _format_line("Status", status),
        _format_line("Sensitivity", sensitivity_level.upper()),
        _format_line("Processing Time", f"{total_time:.2f} ms"),
        _format_line("ROI Coverage", f"{roi_coverage:.2f}% of total area"),
        _format_line("Pixels Ignored", f"{pixels_ignored} (due to warp)"),
        "\n" + "Detection Summary".ljust(22, "-"),
        _format_line("Raw Components", raw_components_count),
        _format_line("After ROI Mask", masked_components_count),
        _format_line("After Morphology", morph_components_count),
        _format_line("Final Accepted Defects", len(accepted_defects)),
        _format_line("Rejected Components", len(rejected_components)),
    ]

    if accepted_defects:
        report_lines.append("\n" + "Accepted Defects".ljust(22, "-"))
        for i, defect in enumerate(accepted_defects):
            report_lines.append(f"  #{i+1:<3} | Area: {defect.area:<5}px | Centroid: {str(defect.centroid)}")

    if rejected_components:
        report_lines.append("\n" + "Rejected Components (Examples)".ljust(22, "-"))
        for item in rejected_components[:5]: # Show up to 5 examples
            component = item["component"]
            reason = item["reason"]
            report_lines.append(f"  - ID {component.id:<4} | Area: {component.area:<5}px | Reason: {reason}")
        if len(rejected_components) > 5:
            report_lines.append(f"  ... and {len(rejected_components) - 5} more.")


    report_lines.append("\n" + "=" * 50)
    return "\n".join(report_lines)


def generate_json_report(
    sensitivity_level: str,
    status: str,
    timings: Dict[str, float],
    roi_coverage: float,
    pixels_ignored: int,
    raw_components_count: int,
    masked_components_count: int,
    morph_components_count: int,
    accepted_defects: List[Defect],
    rejected_components: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Generates a dictionary representation of the report for JSON export."""
    return {
        "metadata": {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "sensitivity": sensitivity_level.upper(),
        },
        "inspection_summary": {
            "status": status,
            "processing_time_ms": sum(timings.values()),
            "roi_coverage_percent": roi_coverage,
            "pixels_ignored_by_warp": pixels_ignored,
        },
        "detection_summary": {
            "raw_components": raw_components_count,
            "after_roi_mask": masked_components_count,
            "after_morphology": morph_components_count,
            "accepted_defect_count": len(accepted_defects),
            "rejected_component_count": len(rejected_components),
        },
        "accepted_defects": [
            {
                "id": i + 1, "area": int(d.area), "centroid": [int(c) for c in d.centroid],
                "bounding_box": {"x": int(d.bounding_box[0]), "y": int(d.bounding_box[1]), "width": int(d.bounding_box[2]), "height": int(d.bounding_box[3])},
            } for i, d in enumerate(accepted_defects)
        ],
        "rejected_components": [
            {
                "id": int(item["component"].id), "area": int(item["component"].area), "reason": item["reason"],
            } for item in rejected_components
        ],
    }

def save_reports(text_report: str, json_report: Dict[str, Any], output_dir: Path):
    """Saves the text and JSON reports to the output directory."""
    try:
        (output_dir / "inspection_report.txt").write_text(text_report)
        print(f"Text report saved to '{output_dir / 'inspection_report.txt'}'")
        with open(output_dir / "inspection_report.json", "w") as f:
            json.dump(json_report, f, indent=4)
        print(f"JSON report saved to '{output_dir / 'inspection_report.json'}'")
    except IOError as e:
        print(f"Error: Could not save reports. Reason: {e}")
