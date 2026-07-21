
import unittest
import sys
import os
from pathlib import Path

# Add the project root to the Python path to allow imports from `src`
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from main import main as run_pipeline

class TestVisionInspectPipeline(unittest.TestCase):

    def setUp(self):
        """Set up for the test case."""
        self.output_dir = Path("output")
        self.report_txt_path = self.output_dir / "inspection_report.txt"
        self.report_json_path = self.output_dir / "inspection_report.json"
        self.final_image_path = self.output_dir / "final_detection.png"

        # Clean up previous run's outputs if they exist
        if self.report_txt_path.exists():
            self.report_txt_path.unlink()
        if self.report_json_path.exists():
            self.report_json_path.unlink()
        if self.final_image_path.exists():
            self.final_image_path.unlink()


    def test_pipeline_runs_and_creates_outputs(self):
        """
        Test that the main pipeline runs without errors and creates the expected output files.
        This is a basic integration test.
        """
        print("\n--- Running Pipeline Integration Test ---")
        try:
            # We need to modify main.py to be callable without displaying images
            # For now, we assume it runs and exits cleanly.
            # A better approach would be to refactor main() into a function
            # that returns the report data.
            # Since main() is already refactored to not show images, we can call it.
            run_pipeline()
        except Exception as e:
            self.fail(f"Pipeline failed with an exception: {e}")

        # Assert that the main output files were created
        self.assertTrue(self.report_txt_path.exists(), "Text report was not created.")
        self.assertTrue(self.report_json_path.exists(), "JSON report was not created.")
        self.assertTrue(self.final_image_path.exists(), "Final detection image was not created.")
        print("--- Integration Test Passed ---")

if __name__ == '__main__':
    unittest.main()
