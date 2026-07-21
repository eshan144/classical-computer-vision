
"""
Module for performance profiling of pipeline stages.
"""
import time
from contextlib import contextmanager
from typing import Dict, List, Tuple

class PipelineProfiler:
    """
    A simple profiler to measure the execution time of different pipeline stages.
    """

    def __init__(self):
        self.timings: Dict[str, float] = {}

    @contextmanager
    def time(self, stage_name: str):
        """A context manager to time a block of code."""
        start_time = time.perf_counter()
        try:
            yield
        finally:
            end_time = time.perf_counter()
            self.timings[stage_name] = (end_time - start_time) * 1000  # Convert to ms

    def get_summary(self) -> Tuple[str, Dict[str, float]]:
        """
        Generates a formatted string report of the timings and returns raw data.

        Returns:
            A tuple containing:
            - The formatted timing report string.
            - The raw timings dictionary.
        """
        if not self.timings:
            return "No stages were profiled.", {}

        report_lines: List[str] = [
            "-" * 40,
            "Pipeline Performance".center(40),
            "-" * 40,
        ]

        total_time = sum(self.timings.values())

        for name, duration in self.timings.items():
            report_lines.append(f"{name:<25} {duration:7.2f} ms")

        report_lines.extend([
            "-" * 40,
            f"{'Total Pipeline Time':<25} {total_time:7.2f} ms",
            "-" * 40,
        ])

        return "\n".join(report_lines), self.timings
