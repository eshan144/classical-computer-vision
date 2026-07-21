
"""
Module for feature-based image alignment.
"""
from typing import Tuple, List, Optional
import cv2
import numpy as np

# Constants
MIN_MATCH_COUNT = 10
LOWE_RATIO = 0.75

def _detect_and_describe(image: np.ndarray) -> Tuple[Tuple, np.ndarray]:
    """
    Detects keypoints and computes descriptors using ORB.
    """
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create()
    keypoints, descriptors = orb.detectAndCompute(gray_image, None)
    if keypoints is None or len(keypoints) < MIN_MATCH_COUNT:
        return None, None
    return keypoints, descriptors

def _match_descriptors(des1: np.ndarray, des2: np.ndarray) -> List[cv2.DMatch]:
    """
    Matches descriptors using BFMatcher with Hamming distance.
    """
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(des1, des2, k=2)
    return matches

def _filter_matches(matches: List[List[cv2.DMatch]]) -> List[cv2.DMatch]:
    """
    Applies Lowe's ratio test to filter for good matches.
    """
    good_matches = []
    for m, n in matches:
        if m.distance < LOWE_RATIO * n.distance:
            good_matches.append(m)
    return good_matches

def _estimate_homography(
    kps1: Tuple, kps2: Tuple, matches: List[cv2.DMatch]
) -> Optional[np.ndarray]:
    """
    Estimates the homography matrix using RANSAC.
    """
    if len(matches) < MIN_MATCH_COUNT:
        print(f"Not enough good matches found - {len(matches)}/{MIN_MATCH_COUNT}")
        return None

    src_pts = np.float32([kps1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kps2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)
    return H

def align_image(
    ref_img: np.ndarray, test_img: np.ndarray
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], List, Tuple, Tuple]:
    """
    Aligns the test image to the reference image.
    """
    ref_kps, ref_des = _detect_and_describe(ref_img)
    test_kps, test_des = _detect_and_describe(test_img)
    if ref_des is None or test_des is None:
        return None, None, [], ref_kps, test_kps

    raw_matches = _match_descriptors(ref_des, test_des)
    good_matches = _filter_matches(raw_matches)

    homography = _estimate_homography(ref_kps, test_kps, good_matches)
    if homography is None:
        return None, None, good_matches, ref_kps, test_kps

    height, width, _ = ref_img.shape
    aligned_test_img = cv2.warpPerspective(test_img, homography, (width, height))

    return aligned_test_img, homography, good_matches, ref_kps, test_kps

def create_valid_roi_mask(aligned_image: np.ndarray, erosion_kernel_size: int = 3) -> np.ndarray:
    """
    Creates a binary mask to identify the valid (non-black) region of a warped image.
    """
    gray = cv2.cvtColor(aligned_image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)

    if erosion_kernel_size > 1:
        kernel = np.ones((erosion_kernel_size, erosion_kernel_size), np.uint8)
        mask = cv2.erode(mask, kernel, iterations=1)

    return mask
