"""Fit independent planar position and velocity components to timestamped RGB detections."""
import numpy as np


def fit_motion(times, xy, now):
    mean_time = times.mean()
    centered = times - mean_time
    velocity = (centered @ xy) / (centered @ centered)
    return xy.mean(axis=0) + (now - mean_time) * velocity, velocity
