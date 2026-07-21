
# VisionInspect

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A modular, classical computer-vision toolkit for automated visual inspection and defect detection. VisionInspect provides a complete, end-to-end pipeline to compare a reference image against a test image, identify differences, and generate professional, explainable reports.

<p align="center">
  <img src="output/final_detection.png" width="800" alt="Final Detection Result">
</p>

## Key Features

- **End-to-End Pipeline**: Implements all stages from image loading to final defect analysis.
- **Configurable Sensitivity**: Easily switch between `LOW`, `MEDIUM`, and `HIGH` sensitivity presets to tune detection for different use cases.
- **Robust Alignment**: Uses ORB feature detection and RANSAC to align images, correcting for rotation and translation.
- **Border Artifact Removal**: Intelligently creates and applies a valid Region of Interest (ROI) mask to ignore black border artifacts caused by image warping.
- **Explainable AI (XAI)**: Generates visualizations that clearly distinguish between accepted defects (red) and rejected noise (yellow).
- **Comprehensive Reporting**: Automatically produces detailed text and JSON reports with performance metrics and defect statistics.

## Pipeline Overview

<p align="center">
  <img src="output/pipeline_overview.png" width="800" alt="Pipeline Overview">
</p>

## Technology Stack

- **Primary Language**: Python 3.10+
- **Core Library**: OpenCV for all computer vision tasks.
- **Numerical Operations**: NumPy for efficient array manipulation.
- **Configuration**: Implemented using Python's `dataclasses` for clean, typed configuration.
- **Testing**: Includes a basic integration test suite using Python's built-in `unittest` framework.

## Project Structure

```
/
├── images/              # Input images
│   ├── reference/
│   └── test/
├── output/              # All generated reports and images (ignored by git)
├── src/                 # Main application package
│   ├── alignment.py
│   ├── analysis.py
│   ├── config.py
│   ├── ...
│   └── types.py
├── tests/               # Test suite
│   └── test_pipeline.py
├── main.py              # Main executable script
├── requirements.txt
└── README.md
```

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-username/VisionInspect.git
cd VisionInspect

# 2. (Optional) Create and activate a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows, use `venv\Scripts\activate`

# 3. Install dependencies
pip install -r requirements.txt
```

## Usage

1.  Place your reference image in `images/reference/`.
2.  Place your test image in `images/test/`.
3.  Update the file paths in `main.py` if necessary.
4.  Choose a sensitivity level (`LOW`, `MEDIUM`, `HIGH`) in `main.py`.
5.  Run the pipeline:

```bash
python main.py
```

All results, including the final annotated image, pipeline overview, and detailed reports (`.txt` and `.json`), will be saved to the `output/` directory.

## Known Limitations

This project is an educational demonstration and has several limitations compared to a production-grade Automated Optical Inspection (AOI) system. Please see the full `PROJECT_REPORT.md` for a detailed discussion.

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.
