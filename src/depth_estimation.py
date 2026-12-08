"""Metric triangulation in the rectified left camera coordinate system."""
import numpy as np


def load_projections(path):
    matrices = {}
    for line in path.read_text().splitlines():
        key, _, value = line.partition(":")
        if key in {"P_rect_02", "P_rect_03"}:
            matrices[key] = np.fromstring(value, sep=" ").reshape(3, 4)
    return matrices["P_rect_02"], matrices["P_rect_03"]


def triangulate(disparity, left, right):
    rows, cols = np.ogrid[:disparity.shape[0], :disparity.shape[1]]
    ray_x = (cols - left[0, 2]) / left[0, 0]
    ray_y = (rows - left[1, 2]) / left[1, 1]
    right_ray_x = (cols - disparity - right[0, 2]) / right[0, 0]
    left_translation = np.linalg.solve(left[:, :3], left[:, 3])
    right_translation = np.linalg.solve(right[:, :3], right[:, 3])
    dx, _, dz = right_translation - left_translation
    denominator = ray_x - right_ray_x
    depth = np.full(disparity.shape, np.nan, dtype=np.float32)
    valid = (disparity > 0) & (denominator > 0)
    np.divide(right_ray_x * dz - dx, denominator, out=depth, where=valid)
    depth[depth <= 0] = np.nan
    distance = depth * np.sqrt(1 + ray_x**2 + ray_y**2)
    return depth, distance
