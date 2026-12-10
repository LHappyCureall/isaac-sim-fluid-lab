"""End-to-end lightweight dual-branch CNN visual residual tossing controller (TossingBot-style).

100% camera-only (zero SKU names, body poses, or contact forces):
- Branch 1: 4x32x32 color-invariant overhead station depth-geometry crop (height, mask, dh/dx, dh/dy)
            aligned to the world throw axis (+y) around the detected part centroid.
- Branch 2: 2x24x24 overhead bin-depth landing patch (pile height, interior validity) around (aim_x, expected_y).
- Branch 3: 8-dim ballistic context (kind/mode flags, throw height, release_y, lane, analytic flight time t_f).
- Output  : predicted landing residual (pred_delta_y_m, pred_delta_x_m) -> ballistic velocity delta dv_cmd
            and optional clamped lateral lane micro-correction.

Training uses PyTorch (CUDA/CPU) in `train_conveyor_cnn_residual.py`; runtime inference uses a
pure-NumPy vectorized forward pass (~0.3 ms) from compact base64-encoded float32 weights in JSON.
"""
import base64
import math
import numpy as np

from clutter_stock import CAM
from conveyor_landing_2d import BOX_INTERIOR_X, BOX_INTERIOR_Y, ROUND_INTERIOR_R
from conveyor_landing_choice import BIN_FLOOR_M, CAMERA_XYZ
from sort_vision import BINS

TOP = 0.118
G = 9.81

OBJ_GRID = 32
OBJ_HALF_M = 0.036  # 72mm x 72mm world crop (2.25 mm/px)
BIN_GRID = 24
BIN_HALF_M = 0.060  # 120mm x 120mm bin landing patch (5.0 mm/px)

_OBJ_OFFS = np.linspace(-OBJ_HALF_M, OBJ_HALF_M, OBJ_GRID, dtype=np.float32)
_OBJ_DX, _OBJ_DY = np.meshgrid(_OBJ_OFFS, -_OBJ_OFFS)  # row 0 = +y (throw forward)

_BIN_OFFS = np.linspace(-BIN_HALF_M, BIN_HALF_M, BIN_GRID, dtype=np.float32)
_BIN_DX, _BIN_DY = np.meshgrid(_BIN_OFFS, -_BIN_OFFS)  # row 0 = +y (back of bin)


def _bilinear_sample(img, u, v, fill=0.0):
    """Vectorized bilinear sample of 2D float array at floating-point pixel coords (u, v)."""
    h, w = img.shape
    valid = (u >= 0.0) & (u <= w - 1.0) & (v >= 0.0) & (v <= h - 1.0)
    uc = np.clip(u, 0.0, w - 1.0001)
    vc = np.clip(v, 0.0, h - 1.0001)
    u0 = np.floor(uc).astype(np.int32)
    v0 = np.floor(vc).astype(np.int32)
    u1 = np.minimum(u0 + 1, w - 1)
    v1 = np.minimum(v0 + 1, h - 1)
    du = uc - u0
    dv = vc - v0
    q00 = img[v0, u0]
    q10 = img[v0, u1]
    q01 = img[v1, u0]
    q11 = img[v1, u1]
    val = (
        (1.0 - du) * (1.0 - dv) * q00
        + du * (1.0 - dv) * q10
        + (1.0 - du) * dv * q01
        + du * dv * q11
    )
    ok = valid & np.isfinite(val)
    return np.where(ok, val, fill).astype(np.float32), ok


def extract_object_crop(depth, xy, view_top_m):
    """Extract 4x32x32 color-invariant world-aligned 2.5D object crop around view['xy']."""
    h, w = depth.shape
    cx, cy, cz = float(CAM[0]), float(CAM[1]), float(CAM[2])
    xc, yc = float(xy[0]), float(xy[1])
    # Project world crop points using representative object depth so scale is metric-exact.
    d_ref = max(0.46, min(0.67, cz - max(TOP + 0.008, float(view_top_m))))
    xw = xc + _OBJ_DX
    yw = yc + _OBJ_DY
    u = w / 2.0 - 0.5 + (xw - cx) * w / d_ref
    v = h / 2.0 - 0.5 - (yw - cy) * w / d_ref
    d_safe = np.where(np.isfinite(depth) & (depth > 0.44) & (depth < 0.68), depth, cz - TOP)
    d_samp, ok = _bilinear_sample(d_safe.astype(np.float32), u, v, fill=cz - TOP)
    height_m = np.where(ok, np.clip(cz - d_samp - TOP, 0.0, 0.070), 0.0).astype(np.float32)
    ch_h = np.clip(height_m / 0.045, 0.0, 1.5)
    ch_mask = (height_m > 0.004).astype(np.float32)
    # Surface height gradients (dx along +x, dy along +y; row 0 is +y so -grad_row is +dy).
    grad_x = np.zeros_like(ch_h)
    grad_y = np.zeros_like(ch_h)
    grad_x[:, 1:-1] = (ch_h[:, 2:] - ch_h[:, :-2]) * 2.5
    grad_y[1:-1, :] = (ch_h[:-2, :] - ch_h[2:, :]) * 2.5
    grad_x = np.clip(grad_x, -1.0, 1.0) * ch_mask
    grad_y = np.clip(grad_y, -1.0, 1.0) * ch_mask
    return np.stack([ch_h, ch_mask, grad_x, grad_y], axis=0).astype(np.float32)


def extract_bin_patch(bin_depth, kind, aim_x, expected_y):
    """Extract 2x24x24 bin-depth landing patch (pile height + interior mask) around (aim_x, expected_y)."""
    h, w = bin_depth.shape
    cx, cy, cz = float(CAMERA_XYZ[0]), float(CAMERA_XYZ[1]), float(CAMERA_XYZ[2])
    bx, by = float(BINS[kind][0]), float(BINS[kind][1])
    xw = float(aim_x) + _BIN_DX
    yw = float(expected_y) + _BIN_DY
    d_ref = cz - BIN_FLOOR_M - 0.015
    u = w / 2.0 - 0.5 + (xw - cx) * w / d_ref
    v = h / 2.0 - 0.5 - (yw - cy) * w / d_ref
    d_safe = np.where(
        np.isfinite(bin_depth) & (bin_depth >= cz - 0.235) & (bin_depth <= cz - BIN_FLOOR_M + 0.004),
        bin_depth,
        cz - BIN_FLOOR_M,
    )
    d_samp, ok = _bilinear_sample(d_safe.astype(np.float32), u, v, fill=cz - BIN_FLOOR_M)
    if kind == "box":
        interior = ok & (np.abs(xw - bx) <= BOX_INTERIOR_X) & (np.abs(yw - by) <= BOX_INTERIOR_Y)
    else:
        interior = ok & (((xw - bx) ** 2 + (yw - by) ** 2) <= ROUND_INTERIOR_R ** 2)
    pile_m = np.where(interior, np.clip(cz - d_samp - BIN_FLOOR_M, 0.0, 0.120), 0.0).astype(np.float32)
    ch_pile = np.clip(pile_m / 0.080, 0.0, 1.5)
    ch_in = interior.astype(np.float32)
    return np.stack([ch_pile, ch_in], axis=0).astype(np.float32)


def build_context_vec(kind, mode, throw_height_m, release_y_m, lane_m, t_f):
    """Build 8-dim normalized ballistic context vector (zero GT/SKU leakage)."""
    return np.array(
        [
            1.0 if kind == "box" else 0.0,
            1.0 if mode == "thick_box" else 0.0,
            1.0 if mode == "thin_round" else 0.0,
            1.0 if mode == "tall_round" else 0.0,
            (float(throw_height_m) - 0.290) / 0.015,
            (float(release_y_m) - 0.025) / 0.015,
            float(lane_m) / 0.050,
            (float(t_f) - 0.180) / 0.030,
        ],
        dtype=np.float32,
    )


def _conv2d_s2_p1_relu_np(x, w, b):
    """Pure-NumPy 2D convolution (k=3, stride=2, pad=1) + ReLU matching PyTorch Conv2d exactly."""
    c_in, h, wi = x.shape
    c_out, _, kh, kw = w.shape
    assert kh == 3 and kw == 3
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="constant")
    oh = (h + 2 - 3) // 2 + 1
    ow = (wi + 2 - 3) // 2 + 1
    # Vectorized im2col via strided views
    s0, s1, s2 = xp.strides
    patches = np.lib.stride_tricks.as_strided(
        xp,
        shape=(c_in, 3, 3, oh, ow),
        strides=(s0, s1, s2, s1 * 2, s2 * 2),
    )
    out = np.einsum("oijk,ijkhw->ohw", w, patches, optimize=True) + b[:, None, None]
    return np.maximum(out, 0.0).astype(np.float32)


def _encode_tensor(arr):
    a = np.asarray(arr, dtype=np.float32)
    return {"shape": list(a.shape), "b64": base64.b64encode(a.tobytes()).decode("ascii")}


def _decode_tensor(spec):
    raw = base64.b64decode(spec["b64"].encode("ascii"))
    return np.frombuffer(raw, dtype=np.float32).reshape(spec["shape"]).copy()


_WEIGHT_CACHE = {}


def _unpack_weights(weights_blob):
    key = id(weights_blob)
    if key not in _WEIGHT_CACHE:
        _WEIGHT_CACHE[key] = {k: _decode_tensor(v) for k, v in weights_blob.items()}
    return _WEIGHT_CACHE[key]


def forward_cnn_np(obj_crop, bin_patch, ctx_vec, weights_blob):
    """Fast pure-NumPy inference for DualBranchResidualCNN (~0.3 ms on CPU)."""
    wt = _unpack_weights(weights_blob)
    h1 = _conv2d_s2_p1_relu_np(obj_crop, wt["obj_c1.weight"], wt["obj_c1.bias"])
    h1 = _conv2d_s2_p1_relu_np(h1, wt["obj_c2.weight"], wt["obj_c2.bias"])
    h1 = _conv2d_s2_p1_relu_np(h1, wt["obj_c3.weight"], wt["obj_c3.bias"])
    f_obj = np.concatenate([h1.mean(axis=(1, 2)), h1.max(axis=(1, 2))], axis=0)

    h2 = _conv2d_s2_p1_relu_np(bin_patch, wt["bin_c1.weight"], wt["bin_c1.bias"])
    h2 = _conv2d_s2_p1_relu_np(h2, wt["bin_c2.weight"], wt["bin_c2.bias"])
    f_bin = np.concatenate([h2.mean(axis=(1, 2)), h2.max(axis=(1, 2))], axis=0)

    feat = np.concatenate([f_obj, f_bin, ctx_vec.astype(np.float32)], axis=0)
    z = np.maximum(wt["fc1.weight"] @ feat + wt["fc1.bias"], 0.0)
    out = wt["fc2.weight"] @ z + wt["fc2.bias"]
    return float(out[0]), float(out[1])  # (pred_delta_y_m, pred_delta_x_m)


def _row_bucket(throw_height_m):
    h = float(throw_height_m)
    return 0 if h <= 0.283 else (1 if h <= 0.296 else 2)


def compute_cnn_residual_throw(
    station_depth,
    bin_depth,
    view,
    kind,
    mode,
    lane_m,
    release_y_m,
    throw_height_m,
    selection,
    cfg,
):
    """Predict ballistic landing residual (dy, dx) via dual-branch CNN and apply physics-coupled compensation.

    Returns (adj_lane_m, adj_rel_y_m, v_cmd_m_s, info_dict).
    """
    sel = selection or {}
    z_pile = float(sel.get("chosen_height_m", 0.012) or 0.012)
    z_surf = BIN_FLOOR_M + z_pile
    thk = max(0.008, float(view["z"]) - TOP)
    expected_y = float(sel.get("expected_y_m", BINS[kind][1]))

    # 1. Size/thickness-aware outer lane & front-rim safety guards.
    adj_lane = float(lane_m)
    adj_rel_y = float(release_y_m)

    max_thick_lane = float(cfg.get("max_thick_box_lane_m", 0.033))
    if kind == "box" and mode == "thick_box" and abs(adj_lane) > max_thick_lane:
        adj_lane = float(np.sign(adj_lane) * max_thick_lane)
    max_normal_box_lane = cfg.get("max_normal_box_lane_m", 0.042)
    if kind == "box" and mode != "thick_box" and max_normal_box_lane is not None and abs(adj_lane) > float(max_normal_box_lane):
        adj_lane = float(np.sign(adj_lane) * float(max_normal_box_lane))

    applied_row2_boost = 0.0
    if throw_height_m >= 0.300:
        if kind == "round":
            applied_row2_boost = float(cfg.get("row2_round_boost_m", 0.005))
        elif mode == "thick_box" and "row2_thick_box_boost_m" in cfg:
            applied_row2_boost = float(cfg["row2_thick_box_boost_m"])
        else:
            applied_row2_boost = float(cfg.get("row2_box_boost_m", 0.009))
        adj_rel_y += applied_row2_boost

    front_rim_y = BINS[kind][1] - (0.095 if kind == "round" else 0.092)
    rim_margin = float(cfg.get(f"rim_margin_{kind}_m", 0.032 if kind == "box" else 0.021)) + float(
        cfg.get("rim_thk_slope", 0.25)
    ) * max(0.0, thk - 0.022)
    adj_rel_y = float(min(adj_rel_y, front_rim_y - rim_margin))

    # 2. Analytic ballistic flight time t_f + Dual-branch CNN visual residual inference.
    drop = max(0.05, float(throw_height_m) - z_surf - 0.5 * thk)
    t_f = float(math.sqrt(2.0 * drop / G))
    aim_x = BINS[kind][0] + adj_lane
    obj_crop = extract_object_crop(station_depth, view["xy"], view["z"])
    bin_patch = extract_bin_patch(bin_depth, kind, aim_x, expected_y)
    ctx_vec = build_context_vec(kind, mode, throw_height_m, adj_rel_y, adj_lane, t_f)

    # Support single CNN or k-fold ensemble of CNNs for ultra-low variance!
    members = cfg["ensemble"] if "ensemble" in cfg else [cfg["weights"]]
    dys, dxs = [], []
    for blob in members:
        dy_m, dx_m = forward_cnn_np(obj_crop, bin_patch, ctx_vec, blob)
        dys.append(dy_m)
        dxs.append(dx_m)
    pred_delta_y = float(np.mean(dys))
    pred_delta_x = float(np.mean(dxs))

    # 3. Physics-coupled longitudinal velocity residual & optional clamped lateral micro-correction.
    gain_y = float(cfg.get(f"residual_gain_{kind}", cfg.get("residual_gain", 0.45)))
    v_base = float(cfg.get(f"v_base_{kind}_m_s", 0.652 if kind == "box" else 0.650))
    dv = -gain_y * (pred_delta_y / max(0.12, t_f))
    row_id = _row_bucket(throw_height_m)
    dv_clip = float(cfg.get(f"max_dv_{kind}_m_s", cfg.get("max_dv_m_s", 0.036)))
    dv_lo = float(cfg.get(f"dv_min_row{row_id}_{kind}_m_s", cfg.get(f"dv_min_row{row_id}_m_s", -dv_clip)))
    dv_hi = float(cfg.get(f"dv_max_row{row_id}_{kind}_m_s", cfg.get(f"dv_max_row{row_id}_m_s", dv_clip)))
    dv = float(np.clip(dv, max(-dv_clip, dv_lo), min(dv_clip, dv_hi)))

    if row_id == 2 and kind == "box" and adj_rel_y < release_y_m + applied_row2_boost - 1e-4:
        pulled_m = (release_y_m + applied_row2_boost) - adj_rel_y
        dv += min(0.022, 0.85 * pulled_m / max(0.14, t_f))
    v_cmd = float(v_base + dv)

    gain_x = float(cfg.get(f"lateral_gain_{kind}", cfg.get("lateral_gain", 0.0)))
    max_dlane = float(cfg.get(f"max_dlane_{kind}_m", 0.008))
    dlane = 0.0
    if gain_x > 0.0:
        dlane = float(np.clip(-gain_x * pred_delta_x, -max_dlane, max_dlane))
        lane_limit = (
            max_thick_lane
            if (kind == "box" and mode == "thick_box")
            else (float(max_normal_box_lane) if kind == "box" else 0.036)
        )
        adj_lane = float(np.clip(adj_lane + dlane, -lane_limit, lane_limit))

    return adj_lane, adj_rel_y, v_cmd, dict(
        model="dual_branch_cnn",
        pred_delta_y_mm=round(pred_delta_y * 1000.0, 2),
        pred_delta_x_mm=round(pred_delta_x * 1000.0, 2),
        t_flight_s=round(t_f, 4),
        dv_m_s=round(dv, 4),
        dlane_mm=round(dlane * 1000.0, 2),
        v_cmd_m_s=round(v_cmd, 4),
        adj_rel_y_m=round(adj_rel_y, 4),
        adj_lane_m=round(adj_lane, 4),
    )


def make_torch_model():
    """Construct the PyTorch DualBranchResidualCNN (requires torch on sys.path)."""
    import torch
    import torch.nn as nn

    class DualBranchResidualCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.obj_c1 = nn.Conv2d(4, 12, kernel_size=3, stride=2, padding=1)
            self.obj_c2 = nn.Conv2d(12, 16, kernel_size=3, stride=2, padding=1)
            self.obj_c3 = nn.Conv2d(16, 16, kernel_size=3, stride=2, padding=1)
            self.bin_c1 = nn.Conv2d(2, 8, kernel_size=3, stride=2, padding=1)
            self.bin_c2 = nn.Conv2d(8, 12, kernel_size=3, stride=2, padding=1)
            self.drop = nn.Dropout(0.15)
            self.fc1 = nn.Linear(32 + 24 + 8, 32)
            self.fc2 = nn.Linear(32, 2)

        def forward(self, obj, bp, ctx):
            h1 = torch.relu(self.obj_c1(obj))
            h1 = torch.relu(self.obj_c2(h1))
            h1 = torch.relu(self.obj_c3(h1))
            f_obj = torch.cat([h1.mean(dim=(2, 3)), h1.amax(dim=(2, 3))], dim=1)

            h2 = torch.relu(self.bin_c1(bp))
            h2 = torch.relu(self.bin_c2(h2))
            f_bin = torch.cat([h2.mean(dim=(2, 3)), h2.amax(dim=(2, 3))], dim=1)

            feat = torch.cat([f_obj, f_bin, ctx], dim=1)
            z = torch.relu(self.fc1(self.drop(feat)))
            return self.fc2(z)

    return DualBranchResidualCNN()


def export_torch_weights(model):
    """Export PyTorch DualBranchResidualCNN state_dict to compact base64 float32 JSON dict."""
    state = model.state_dict()
    return {k: _encode_tensor(v.detach().cpu().numpy()) for k, v in state.items()}
