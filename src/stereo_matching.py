"""Disparity in pixels from the rectified KITTI stereo pair."""
import cv2
import numpy as np


def compute_sgbm(left, right):
    left_gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    window = 5
    matcher = cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=128, blockSize=window,
        P1=8 * window**2, P2=32 * window**2, disp12MaxDiff=1,
        uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    return matcher.compute(left_gray, right_gray).astype(np.float32) / 16
