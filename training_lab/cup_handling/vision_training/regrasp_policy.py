"""Learn a bounded planar grasp correction from measured training approaches (mm)."""
import numpy as np


def fit_policy(samples):
    errors = np.asarray([s["rgb_minus_tcp_mm"] for s in samples], dtype=float)
    labels = np.asarray([s["label_cup_minus_tcp_mm"] for s in samples], dtype=float)
    failed = np.array([not s["lifted"] or s["new_tip"] for s in samples])
    if not failed.any() or failed.all():
        raise ValueError("Training requires both clean pickups and failed or tipped first attempts.")
    design = np.column_stack([errors, np.ones(len(errors))])
    if np.linalg.matrix_rank(design) != 3 or not np.isfinite(np.c_[design, labels]).all():
        raise ValueError("Insufficient or invalid XY training measurements.")
    weights = np.linalg.lstsq(design, labels, rcond=None)[0]
    radii = np.linalg.norm(errors, axis=1)

    def risk(threshold):
        # Missing a bad approach costs more than an unnecessary hover correction.
        intervene = radii >= threshold
        return int(4 * sum(failed & ~intervene) + sum(~failed & intervene)), threshold

    threshold = min((3., 6., 9., 12., 15.), key=risk)
    return dict(kind="rgb_fk_regrasp_mm_v1", matrix=weights.tolist(), threshold_mm=threshold,
                cap_mm=34., training_samples=len(samples), failed_first_attempts=int(failed.sum()))


def correction(policy, error):
    if policy is None or np.linalg.norm(error) < policy["threshold_mm"]:
        return np.zeros(2)
    delta = np.r_[error, 1.] @ np.asarray(policy["matrix"])
    return delta * min(1., policy["cap_mm"] / max(np.linalg.norm(delta), 1.e-9))
