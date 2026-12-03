"""Metric footprint and rotation-insensitive support harmonics from one real RGB-D mask."""
import numpy as np


_angles = np.arange(128) * (2 * np.pi / 128)
_NORMALS = np.array([np.cos(_angles), np.sin(_angles)])


def outline_features(area_pixels, widths, heights, depths, image_width, aligned_hull):
    mm_per_pixel = 1000.0 * float(np.median(depths)) / image_width
    best = int(np.argmin(widths * heights))
    short, long = sorted((widths[best] * mm_per_pixel, heights[best] * mm_per_pixel))
    support = np.max(aligned_hull @ _NORMALS, axis=0)
    frequencies = np.abs(np.fft.rfft(support))
    if not (0 < mm_per_pixel and frequencies[0] > 0):
        raise ValueError("Invalid depth or degenerate projected outline")
    values = np.r_[area_pixels * mm_per_pixel ** 2, short, long, frequencies[3:9] / frequencies[0]]
    if not np.isfinite(values).all():
        raise ValueError("Non-finite RGB-D outline measurement")
    return values.tolist()
