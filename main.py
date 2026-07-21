
import cv2
from pathlib import Path
from typing import Dict

# --- VisionInspect Modules ---
from src.alignment import align_image, create_valid_roi_mask
from src.differencing import to_grayscale, absolute_difference, apply_roi_mask
from src.thresholding import otsu_threshold
from src.morphology import create_kernel, opening, closing, KernelShape
from src.analysis import find_all_components, filter_defects
from src.profiling import PipelineProfiler
from src.reporting import generate_text_report, generate_json_report, save_reports
from src.visualization import create_pipeline_overview, draw_final_results
from src.config import CONFIG_MAP, Sensitivity
from src.types import ImageLoader

def main():
    """Main function for the complete VisionInspect pipeline."""
    # --- Configuration ---
    output_dir = Path("output")
    reference_image_path = Path("images/reference/reference.jpg")
    test_image_path = Path("images/test/test.jpg")
    output_dir.mkdir(exist_ok=True)

    SENSITIVITY_LEVEL = Sensitivity.MEDIUM  # Change this to Sensitivity.LOW or Sensitivity.MEDIUM as needed
    cfg = CONFIG_MAP[SENSITIVITY_LEVEL]

    # --- Initialization ---
    profiler = PipelineProfiler()
    pipeline_images: Dict[str, any] = {}

    try:
        # =========== Stage 1: Image Loading ===========
        with profiler.time("Image Loading"):
            ref_loader = ImageLoader(reference_image_path)
            test_loader = ImageLoader(test_image_path)
        pipeline_images["Reference"] = ref_loader.image
        pipeline_images["Test"] = test_loader.image

        # =========== Stage 2: Image Alignment & ROI Mask Creation ===========
        with profiler.time("Image Alignment"):
            aligned_test_img, _, _, _, _ = align_image(ref_loader.image, test_loader.image)
        if aligned_test_img is None:
            print("Alignment failed. Exiting.")
            return
        pipeline_images["Aligned"] = aligned_test_img
        cv2.imwrite(str(output_dir / "03_aligned.png"), aligned_test_img)

        with profiler.time("ROI Mask Creation"):
            valid_roi_mask = create_valid_roi_mask(aligned_test_img)
        pipeline_images["Valid ROI Mask"] = valid_roi_mask
        cv2.imwrite(str(output_dir / "valid_mask.png"), valid_roi_mask)

        # =========== Stage 3: Preprocessing & Differencing ===========
        with profiler.time("Image Differencing"):
            ref_gray = to_grayscale(ref_loader.image)
            aligned_gray = to_grayscale(aligned_test_img)
            raw_diff = absolute_difference(ref_gray, aligned_gray)
            masked_diff = apply_roi_mask(raw_diff, valid_roi_mask)
        pipeline_images["Difference"] = masked_diff
        cv2.imwrite(str(output_dir / "masked_difference.png"), masked_diff)


        # =========== Stage 4: Thresholding ===========
        with profiler.time("Thresholding"):
            thresh_mask, _ = otsu_threshold(masked_diff)
        pipeline_images["Threshold"] = thresh_mask

        # =========== Stage 5: Morphological Operations ===========
        with profiler.time("Morphology"):
            open_kernel = create_kernel(KernelShape.ELLIPSE, cfg.morphology.open_kernel_size)
            close_kernel = create_kernel(KernelShape.ELLIPSE, cfg.morphology.close_kernel_size)
            opened_mask = opening(thresh_mask, open_kernel)
            clean_mask = closing(opened_mask, close_kernel)
        pipeline_images["Clean Mask"] = clean_mask

        # =========== Stage 6: Connected Components & Analysis ===========
        with profiler.time("Connected Components"):
            raw_components = find_all_components(raw_diff, cfg.analysis.connectivity) # Before any masking
            masked_components = find_all_components(thresh_mask, cfg.analysis.connectivity) # After thresholding
            morph_components = find_all_components(clean_mask, cfg.analysis.connectivity)
            accepted_defects, rejected_components = filter_defects(morph_components, cfg.analysis)

        # =========== Stage 7: Visualization & Reporting ===========
        with profiler.time("Visualization/Reporting"):
            status = "PASS" if not accepted_defects else "FAIL"
            total_pixels = ref_loader.image.shape[0] * ref_loader.image.shape[1]
            valid_pixels = cv2.countNonZero(valid_roi_mask)
            roi_coverage = (valid_pixels / total_pixels) * 100
            pixels_ignored = total_pixels - valid_pixels

            final_result_img = draw_final_results(
                aligned_test_img, accepted_defects, rejected_components, status,
                SENSITIVITY_LEVEL, sum(profiler.timings.values())
            )
            cv2.imwrite(str(output_dir / "final_detection.png"), final_result_img)

            overview_montage = create_pipeline_overview(pipeline_images, target_shape=ref_loader.image.shape)
            cv2.imwrite(str(output_dir / "pipeline_overview.png"), overview_montage)

            text_report = generate_text_report(
                SENSITIVITY_LEVEL, status, profiler.timings, roi_coverage, pixels_ignored,
                len(raw_components), len(masked_components), len(morph_components),
                accepted_defects, rejected_components
            )
            json_report = generate_json_report(
                SENSITIVITY_LEVEL, status, profiler.timings, roi_coverage, pixels_ignored,
                len(raw_components), len(masked_components), len(morph_components),
                accepted_defects, rejected_components
            )
            save_reports(text_report, json_report, output_dir)

        print(text_report)
        print("\nPipeline finished. All outputs saved to 'output' directory.")

    except (FileNotFoundError, IOError, ValueError) as e:
        print(f"\nAN ERROR OCCURRED: {e}")

if __name__ == "__main__":
    main()
