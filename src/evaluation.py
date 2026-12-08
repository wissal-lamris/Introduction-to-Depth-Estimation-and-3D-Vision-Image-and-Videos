"""Stereo depth evaluation against KITTI disparity on held-out scenes."""
import cv2
import numpy as np

from src.depth_estimation import load_projections, triangulate
from src.stereo_matching import compute_sgbm


def evaluate_depth(folder, scenes, read_image):
    squared_error = absolute_error = 0.0
    reference_count = matched_count = 0
    for scene in scenes:
        name = f"{scene}_10.png"
        left = read_image(folder / "image_2" / name)
        right = read_image(folder / "image_3" / name)
        truth = read_image(folder / "disp_occ_0" / name, cv2.IMREAD_UNCHANGED)
        cameras = load_projections(folder / "calib_cam_to_cam" / f"{scene}.txt")
        predicted, _ = triangulate(compute_sgbm(left, right), *cameras)
        expected, _ = triangulate(truth.astype(np.float32) / 256, *cameras)
        reference = np.isfinite(expected)
        matched = reference & np.isfinite(predicted)
        errors = predicted[matched].astype(np.float64) - expected[matched]
        reference_count += int(reference.sum())
        matched_count += len(errors)
        absolute_error += float(np.abs(errors).sum())
        squared_error += float(np.square(errors).sum())
    if not matched_count:
        raise ValueError("No comparable KITTI depth pixels.")
    return {
        "scenes": len(scenes), "reference_pixels": reference_count, "compared_pixels": matched_count,
        "coverage": matched_count / reference_count, "mae_m": absolute_error / matched_count,
        "rmse_m": (squared_error / matched_count) ** 0.5,
    }
