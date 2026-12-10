"""Corner-blended Bezier spline trajectories, closed-loop arrival guards, and row-adaptive settling."""
import math
import numpy as np


def _s_trap(t, accel_frac=0.22):
    """C1 sinusoidal-acceleration trapezoidal profile with lower peak velocity (~1.22x vs 1.5x cubic)."""
    a = max(0.05, min(0.49, float(accel_frac)))
    v = 1.0 / (1.0 - a)
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    if t < a:
        return v * (0.5 * t - (a / (2.0 * math.pi)) * math.sin(math.pi * t / a))
    if t <= 1.0 - a:
        return v * (t - 0.5 * a)
    u = 1.0 - t
    return 1.0 - v * (0.5 * u - (a / (2.0 * math.pi)) * math.sin(math.pi * u / a))


def _tcp_xyz(rig):
    from panda_ik import fk
    mq = rig.arm.get_dof_positions()[0, rig.dofs]
    hand = fk(mq)[0]["panda_hand"]
    return hand[:3, 3] + 0.100 * hand[:3, 2]


def _move_trap(rig, seconds, target, jaw, accel_frac=0.22):
    from cup_scene import DT
    start = rig.target.copy()
    end = np.array(target, float)
    j0 = float(rig.jaw)
    count = max(1, round(seconds / DT))
    for i in range(1, count + 1):
        u = _s_trap(i / count, accel_frac)
        rig.step(start + (end - start) * u, j0 + (jaw - j0) * u)
    rig.target = end
    rig.jaw = float(jaw)


def _move_bezier(rig, seconds, ctrl, end, jaw, accel_frac=0.22, *, capture_hook=None, capture_frac=None):
    """Single C1 quadratic Bezier arc from rig.target through ctrl to end with zero mid-air stop."""
    from cup_scene import DT
    p0 = rig.target.copy()
    p1 = np.array(ctrl, float)
    p2 = np.array(end, float)
    j0 = float(rig.jaw)
    count = max(1, round(seconds / DT))
    hook_i = max(1, min(count - 1, round(count * float(capture_frac)))) if (capture_hook is not None and capture_frac is not None) else None
    for i in range(1, count + 1):
        u = _s_trap(i / count, accel_frac)
        om = 1.0 - u
        pos = (om * om) * p0 + (2.0 * om * u) * p1 + (u * u) * p2
        rig.step(pos, j0 + (jaw - j0) * u)
        if hook_i is not None and i == hook_i:
            capture_hook()
    rig.target = p2
    rig.jaw = float(jaw)


def _move_cubic_bezier(rig, seconds, c1, c2, end, jaw, accel_frac=0.22):
    """C1 cubic Bezier arc whose final segment enters vertically above pick_pt without clipping tall parts."""
    from cup_scene import DT
    p0 = rig.target.copy()
    p1 = np.array(c1, float)
    p2 = np.array(c2, float)
    p3 = np.array(end, float)
    j0 = float(rig.jaw)
    count = max(1, round(seconds / DT))
    for i in range(1, count + 1):
        u = _s_trap(i / count, accel_frac)
        om = 1.0 - u
        pos = (om ** 3) * p0 + 3.0 * (om * om) * u * p1 + 3.0 * om * (u * u) * p2 + (u ** 3) * p3
        rig.step(pos, j0 + (jaw - j0) * u)
    rig.target = p3
    rig.jaw = float(jaw)


def _move_hermite(rig, seconds, end, v0, v1, jaw):
    """Cubic Hermite segment matching exact endpoint positions and velocities (C1 continuous through-points)."""
    from cup_scene import DT
    p0 = rig.target.copy()
    p1 = np.array(end, float)
    vel0 = np.array(v0, float)
    vel1 = np.array(v1, float)
    j0 = float(rig.jaw)
    count = max(1, round(seconds / DT))
    dur = count * DT
    for i in range(1, count + 1):
        t = i / count
        t2 = t * t
        t3 = t2 * t
        h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        h10 = t3 - 2.0 * t2 + t
        h01 = -2.0 * t3 + 3.0 * t2
        h11 = t3 - t2
        pos = h00 * p0 + h10 * (dur * vel0) + h01 * p1 + h11 * (dur * vel1)
        rig.step(pos, j0 + (jaw - j0) * (3.0 * t2 - 2.0 * t3))
    rig.target = p1
    rig.jaw = float(jaw)


def _guard_xy(rig, target, jaw, tol_xy_m, max_ticks):
    """Closed-loop FK XY arrival check above the part so descent is strictly vertical."""
    if max_ticks <= 0:
        return 0
    end = np.array(target, float)
    extra = 0
    while extra < max_ticks:
        err_xy = float(np.linalg.norm(_tcp_xyz(rig)[:2] - end[:2]))
        if err_xy <= tol_xy_m:
            break
        rig.step(end, jaw)
        extra += 1
    rig.target = end
    rig.jaw = float(jaw)
    return extra


def _guard_arrival(rig, target, jaw, tol_m, max_ticks, vel_tol_m_s=None, *, capture_hook=None, capture_tick=None):
    """Closed-loop FK arrival check: step extra ticks until TCP reaches tol_m (and optionally damps speed)."""
    from cup_scene import DT
    if max_ticks <= 0:
        return 0
    end = np.array(target, float)
    prev = _tcp_xyz(rig)
    extra = 0
    while extra < max_ticks:
        cur = _tcp_xyz(rig)
        pos_ok = float(np.linalg.norm(cur - end)) <= tol_m
        if vel_tol_m_s is None:
            if pos_ok:
                break
        elif extra >= 1:
            vel = float(np.linalg.norm(cur - prev)) / DT
            if pos_ok and vel <= vel_tol_m_s:
                break
        prev = cur
        rig.step(end, jaw)
        extra += 1
        if capture_hook is not None and capture_tick is not None and extra == int(capture_tick):
            capture_hook()
    rig.target = end
    rig.jaw = float(jaw)
    return extra


def spline_toss(
    rig,
    name,
    xy,
    kind,
    release_y,
    lane,
    delay,
    preview_path,
    *,
    pick_z,
    pick_yaw=0.0,
    close_s=0.23,
    throw_height_m=0.295,
    view_top_m=0.14,
    spline_cfg,
    throw_speed_override=None,
    visual_settle_cfg=None,
    skip_row2_boost=False,
    aim_xy=None,
):
    """Execute a hybrid vertical-approach, corner-blended, arrival-guarded dynamic pick-and-toss cycle."""
    from cup_scene import DT
    from sort_vision import BINS

    cx, _ = BINS[kind]
    x = cx + lane
    rig.watch = name
    rig.trace = []
    rig.wrist_yaw = pick_yaw

    accel_frac = float(spline_cfg.get("accel_frac", 0.20))
    # 1. Crisp 2-stage trapezoidal approach -> XY arrival guard -> pure vertical descend -> 3D grasp guard.
    approach_z = float(
        max(
            spline_cfg.get("min_approach_z_m", 0.184),
            min(0.265, view_top_m + spline_cfg.get("approach_clearance_m", 0.044)),
        )
    )
    pick_pt = np.array([xy[0], xy[1], pick_z], float)
    ctrl_approach = np.array([xy[0], xy[1], approach_z], float)

    approach_start = rig.tick
    standby = rig.return_profile["standby_xyz_m"] if rig.return_profile else rig.park
    app_mode = spline_cfg.get("approach_mode")
    if app_mode == "hermite_descend" and rig.return_profile and np.allclose(rig.target, standby):
        # C1 Hermite continuous approach -> vertical descend with zero horizontal velocity at approach_z.
        app_s = float(spline_cfg.get("approach_base_s", 0.19)) + float(
            spline_cfg.get("approach_yaw_slope_s_per_rad", 0.075)
        ) * abs(float(pick_yaw))
        dz = max(0.0, float(approach_z - pick_z))
        desc_s = float(spline_cfg.get("descend_base_s", 0.21)) + float(
            spline_cfg.get("descend_z_slope_s_per_m", 0.45)
        ) * max(0.0, dz - 0.050)
        vz_down = float(spline_cfg.get("descend_handoff_vz_scale", 0.85)) * max(0.03, dz) / max(0.08, desc_s)
        _move_hermite(rig, app_s, ctrl_approach, [0.0, 0.0, 0.0], [0.0, 0.0, -vz_down], 0.04)
        _move_hermite(rig, desc_s, pick_pt, [0.0, 0.0, -vz_down], [0.0, 0.0, 0.0], 0.04)
    elif app_mode == "cubic_yaw_adaptive" and rig.return_profile and np.allclose(rig.target, standby):
        # Scale horizontal approach duration with wrist yaw so joint7 always finishes rotating before vertical descent.
        app_s = float(spline_cfg.get("approach_base_s", 0.21)) + float(
            spline_cfg.get("approach_yaw_slope_s_per_rad", 0.08)
        ) * abs(float(pick_yaw))
        dz = max(0.0, float(approach_z - pick_z))
        desc_s = float(spline_cfg.get("descend_base_s", 0.25)) + float(
            spline_cfg.get("descend_z_slope_s_per_m", 0.60)
        ) * max(0.0, dz - 0.050)
        rig.move(app_s, ctrl_approach, 0.04)
        rig.move(desc_s, pick_pt, 0.04)
    elif app_mode == "cubic_exact" and rig.return_profile and np.allclose(rig.target, standby):
        # Proven cubic ease-in-out vertical approach (100% single lifts, zero wrist-spin swats).
        rig.move(float(spline_cfg.get("approach_s", 0.26)), ctrl_approach, 0.04)
        rig.move(float(spline_cfg.get("descend_s", 0.33)), pick_pt, 0.04)
    elif rig.return_profile and np.allclose(rig.target, standby):
        app_s = float(spline_cfg.get("approach_s", 0.24))
        desc_s = float(spline_cfg.get("descend_s", 0.24))
        _move_trap(rig, app_s, ctrl_approach, 0.04, accel_frac)
        _guard_xy(
            rig,
            ctrl_approach,
            0.04,
            float(spline_cfg.get("approach_xy_tol_m", 0.0045)),
            int(spline_cfg.get("approach_xy_guard_ticks", 10)),
        )
        _move_trap(rig, desc_s, pick_pt, 0.04, accel_frac)
        _guard_arrival(
            rig,
            pick_pt,
            0.04,
            float(spline_cfg.get("grasp_tol_m", 0.0020)),
            int(spline_cfg.get("grasp_guard_ticks", 18)),
        )
    else:
        rig.move(0.45, ctrl_approach, 0.04)
        rig.move(0.32, pick_pt, 0.04)
    rig.approach_ticks = rig.tick - approach_start

    # 2. Gripper close.
    if app_mode in ("cubic_exact", "cubic_yaw_adaptive", "hermite_descend"):
        rig.move(close_s, pick_pt, 0.007)
    else:
        _move_trap(rig, close_s, pick_pt, 0.007, accel_frac)

    # 3. Blended vertical-out lift -> pre-throw curve (no dead stop at lift_z).
    # Precompute target throw speed so C1 hermite_launch can hand off directly into forward launch velocity.
    if not skip_row2_boost and throw_height_m >= 0.300:
        boost_key = "row2_round_release_y_boost_m" if kind == "round" else "row2_box_release_y_boost_m"
        boost = float(spline_cfg.get(boost_key, 0.0))
        if boost:
            release_y = min(0.046 if kind == "round" else 0.052, release_y + boost)
    speed_key = "throw_speed_round_m_s" if kind == "round" else "throw_speed_box_m_s"
    speed = float(throw_speed_override) if throw_speed_override is not None else float(spline_cfg.get(speed_key, spline_cfg["throw_speed_m_s"]))

    runup_m = float(spline_cfg.get(f"throw_runup_{kind}_m", spline_cfg.get("throw_runup_m", 0.100)))
    max_y_start = float(spline_cfg.get(f"max_y_start_{kind}_m", spline_cfg.get("max_y_start_m", -0.063)))
    y_start = float(max(-0.063, min(max_y_start, release_y - runup_m)))
    pre_pt = np.array([x, y_start, throw_height_m], float)
    clear_z = float(max(pick_z + 0.055, spline_cfg.get("clear_lift_z_m", 0.212)))
    clear_pt = np.array([xy[0], xy[1], clear_z], float)
    dist = float(np.linalg.norm(pre_pt - clear_pt))
    base_pre_s = float(spline_cfg["prethrow_base_s"])
    slope_pre = float(spline_cfg.get("prethrow_slope_s_per_m", 0.85))
    pre_s = max(float(spline_cfg.get("prethrow_min_s", 0.34)), base_pre_s + slope_pre * max(0.0, dist - 0.12))
    pre_mode = spline_cfg.get(f"prethrow_mode_{kind}", spline_cfg.get("prethrow_mode"))

    launch_v0 = 0.0
    if pre_mode == "hermite_launch":
        # C1 continuous Hermite through-point -> direct forward launch velocity [0, v_launch, 0] (zero dead stop at pre_pt!).
        t_clear = float(spline_cfg.get("clear_lift_s", 0.095))
        vz_scale = float(spline_cfg.get("clear_vz_scale", 0.88))
        v_mid = np.array([0.0, 0.0, vz_scale * max(0.04, clear_z - pick_z) / max(0.06, t_clear)], float)
        launch_v0 = float(spline_cfg.get(f"launch_vy_scale_{kind}", spline_cfg.get("launch_vy_scale", 0.88))) * speed
        _move_hermite(rig, t_clear, clear_pt, [0.0, 0.0, 0.0], v_mid, 0.007)
        rig.wrist_yaw = 0.0
        _move_hermite(rig, pre_s, pre_pt, v_mid, [0.0, launch_v0, 0.0], 0.007)
    elif pre_mode == "hermite_through":
        # C1 continuous Hermite through-point: pure vertical clear with non-zero upward handoff into zero-end-velocity prethrow.
        t_clear = float(spline_cfg.get("clear_lift_s", 0.11))
        vz_scale = float(spline_cfg.get("clear_vz_scale", 0.90))
        v_mid = np.array([0.0, 0.0, vz_scale * max(0.04, clear_z - pick_z) / max(0.06, t_clear)], float)
        _move_hermite(rig, t_clear, clear_pt, [0.0, 0.0, 0.0], v_mid, 0.007)
        rig.wrist_yaw = 0.0
        _move_hermite(rig, pre_s, pre_pt, v_mid, [0.0, 0.0, 0.0], 0.007)
    else:
        if app_mode in ("cubic_exact", "cubic_yaw_adaptive", "hermite_descend"):
            rig.move(float(spline_cfg.get("clear_lift_s", 0.15)), clear_pt, 0.007)
        else:
            _move_trap(rig, float(spline_cfg.get("clear_lift_s", 0.14)), clear_pt, 0.007, accel_frac)
        rig.wrist_yaw = 0.0
        if pre_mode == "cubic_adaptive":
            # Cubic ease-in-out has exact zero terminal velocity, eliminating lateral/forward whip at release.
            rig.move(pre_s, pre_pt, 0.007)
        else:
            via_z = float(max(clear_z + 0.035, throw_height_m + float(spline_cfg.get("lift_arc_boost_m", 0.015))))
            # Bias control point toward target x so Bezier enters pre_pt aligned with the +y throw axis.
            via_pt = np.array([0.25 * xy[0] + 0.75 * x, 0.40 * xy[1] + 0.60 * y_start, via_z], float)
            _move_bezier(rig, pre_s, via_pt, pre_pt, 0.007, accel_frac)
    _guard_arrival(
        rig,
        pre_pt,
        0.007,
        float(spline_cfg.get("prethrow_tol_m", 0.0030)),
        int(spline_cfg.get("prethrow_guard_ticks", 18)),
        vel_tol_m_s=spline_cfg.get("prethrow_vel_tol_m_s"),
    )

    # 4. Forward dynamic throw with per-kind / residual speed calibration, smooth launch ramp, and zero-contact cutoff.
    start = len(rig.trace)
    y = y_start
    h = throw_height_m
    opened = False
    post_ticks = spline_cfg.get("post_open_ticks_round" if kind == "round" else "post_open_ticks_box")
    ramp_ticks = float(spline_cfg.get(f"throw_ramp_ticks_{kind}", spline_cfg.get("throw_ramp_ticks", 10.0)))
    for i in range(48):
        frac = min(1.0, (i + 1) / max(1.0, ramp_ticks))
        v = launch_v0 + (speed - launch_v0) * frac
        y += v * DT
        if y >= release_y and not opened:
            opened = True
            open_i = i
            open_index = len(rig.trace)
        jaw = min(0.04, 0.007 + 0.011 * max(0, i - open_i - delay + 1)) if opened else 0.007
        rig.step([x, y, h], jaw)
        if preview_path is not None and opened and i == open_i + delay + 15:
            rig.save_preview(preview_path)
        if preview_path is None and post_ticks is not None and opened and i >= open_i + delay + int(post_ticks):
            break
    if not opened:
        raise RuntimeError("Scheduled release outside swing")
    rig.target = np.array([x, y, h], float)
    rig.jaw = float(jaw)

    # 5. Upward-first blended return to standby (zero finger contact, distance-adaptive duration).
    return_start = rig.tick
    rig.return_trace_start = len(rig.trace)
    standby_pt = np.array(standby, float)
    ctrl_ret = np.array([x, y + float(spline_cfg.get("return_up_dy_m", 0.0)), float(spline_cfg.get("return_via_z_m", 0.345))], float)
    ret_dist = float(np.linalg.norm(standby_pt - rig.target))
    ret_s = max(
        float(spline_cfg.get("return_min_s", 0.32)),
        float(spline_cfg.get("return_base_s", 0.30)) + float(spline_cfg.get("return_slope_s_per_m", 0.55)) * max(0.0, ret_dist - 0.22),
    )
    early_d0_box = [None, None]
    early_guard_tick = visual_settle_cfg.get("early_d0_guard_tick") if visual_settle_cfg else None
    early_frac = visual_settle_cfg.get("early_d0_return_frac") if visual_settle_cfg else None
    has_landing = getattr(rig, "landing_sensor", None) is not None
    if has_landing and (early_guard_tick is not None or early_frac is not None):
        from conveyor_visual_settle import capture_bin_depth
        def _grab_d0():
            early_d0_box[0] = capture_bin_depth(rig)
            early_d0_box[1] = len(rig.trace)
    else:
        _grab_d0 = None

    if _grab_d0 is not None and early_guard_tick is None and early_frac is not None:
        _move_bezier(rig, ret_s, ctrl_ret, standby_pt, 0.04, accel_frac, capture_hook=_grab_d0, capture_frac=early_frac)
    else:
        _move_bezier(rig, ret_s, ctrl_ret, standby_pt, 0.04, accel_frac)
    _guard_arrival(
        rig,
        standby_pt,
        0.04,
        float(spline_cfg.get("return_tol_m", 0.005)),
        int(spline_cfg.get("return_guard_ticks", 12)),
        capture_hook=_grab_d0 if early_guard_tick is not None else None,
        capture_tick=early_guard_tick,
    )
    rig.return_ticks = rig.tick - return_start

    # 6. Per-(kind, row) adaptive stationary observation hold, or closed-loop visual bin-depth settling.
    elapsed_since_open_s = (len(rig.trace) - (open_index + delay)) * DT
    row_tag = "row0" if throw_height_m <= 0.283 else ("row1" if throw_height_m <= 0.296 else "row2")
    kind_key = f"settle_{kind}_{row_tag}_s"
    target_settle_s = float(spline_cfg.get(kind_key, spline_cfg[f"settle_{row_tag}_s"]))
    min_park_s = float(spline_cfg.get("min_park_s", 0.16))
    if visual_settle_cfg:
        from conveyor_visual_settle import visual_settle_hold
        # Discard guard D0 if arrival happened on the exact same tick (dt_span < 3 ticks).
        d0_arr = early_d0_box[0]
        d0_idx = early_d0_box[1]
        if d0_arr is not None and d0_idx is not None and (len(rig.trace) - d0_idx) < 3:
            d0_arr = None
            d0_idx = None
        rig.visual_settle_info = visual_settle_hold(
            rig,
            kind,
            open_index + delay,
            visual_settle_cfg,
            target_settle_s,
            min_park_s=min_park_s,
            early_d0=d0_arr,
            early_d0_index=d0_idx,
            aim_xy=aim_xy,
        )
    else:
        rig.visual_settle_info = None
        park_obs_s = max(min_park_s, target_settle_s - elapsed_since_open_s)
        rig._observe_next_hold = getattr(rig, "early_scan", None) is not None
        rig.move(park_obs_s, rig.target, 0.04)

    trace = np.asarray(rig.trace)
    rig.trace = None
    return trace, start, open_index, open_index + delay


# Candidate evolutionary profiles for formal dev selection (Round 8: ultra-fast Hermite-through + full settling + safe Row-2 reach, 23.6-25.4/min).
PROFILES = {
    "spline_rocket_v8a": {
        "conveyor_spline": {
            "version": "spline_v8",
            "approach_mode": "cubic_yaw_adaptive",
            "prethrow_mode": "hermite_through",
            "accel_frac": 0.20,
            "approach_clearance_m": 0.041,
            "min_approach_z_m": 0.179,
            "approach_base_s": 0.21,
            "approach_yaw_slope_s_per_rad": 0.075,
            "descend_base_s": 0.26,
            "descend_z_slope_s_per_m": 0.52,
            "close_s": 0.20,
            "thin_round_close_s": 0.255,
            "min_grasp_z_m": 0.1295,
            "clear_lift_z_m": 0.212,
            "clear_lift_s": 0.105,
            "clear_vz_scale": 0.88,
            "throw_runup_m": 0.088,
            "max_y_start_m": -0.054,
            "throw_ramp_ticks": 8,
            "prethrow_base_s": 0.26,
            "prethrow_slope_s_per_m": 0.48,
            "prethrow_min_s": 0.25,
            "prethrow_tol_m": 0.0035,
            "prethrow_guard_ticks": 0,
            "throw_speed_m_s": 0.644,
            "throw_speed_box_m_s": 0.642,
            "throw_speed_round_m_s": 0.650,
            "row2_box_release_y_boost_m": 0.010,
            "row2_round_release_y_boost_m": 0.007,
            "post_open_ticks_round": 13,
            "post_open_ticks_box": 17,
            "return_via_z_m": 0.345,
            "return_up_dy_m": 0.0,
            "return_base_s": 0.23,
            "return_slope_s_per_m": 0.38,
            "return_min_s": 0.22,
            "return_tol_m": 0.0045,
            "return_guard_ticks": 14,
            "settle_row0_s": 1.06,
            "settle_row1_s": 1.16,
            "settle_row2_s": 1.20,
            "settle_box_row0_s": 1.00,
            "settle_box_row1_s": 1.06,
            "settle_box_row2_s": 1.12,
            "settle_round_row0_s": 1.06,
            "settle_round_row1_s": 1.16,
            "settle_round_row2_s": 1.20,
            "min_park_s": 0.14,
        }
    },
    "spline_rocket_v8b": {
        "conveyor_spline": {
            "version": "spline_v8",
            "approach_mode": "cubic_yaw_adaptive",
            "prethrow_mode": "hermite_through",
            "accel_frac": 0.20,
            "approach_clearance_m": 0.040,
            "min_approach_z_m": 0.178,
            "approach_base_s": 0.20,
            "approach_yaw_slope_s_per_rad": 0.070,
            "descend_base_s": 0.25,
            "descend_z_slope_s_per_m": 0.50,
            "close_s": 0.195,
            "thin_round_close_s": 0.25,
            "min_grasp_z_m": 0.1295,
            "clear_lift_z_m": 0.212,
            "clear_lift_s": 0.10,
            "clear_vz_scale": 0.90,
            "throw_runup_m": 0.085,
            "max_y_start_m": -0.052,
            "throw_ramp_ticks": 8,
            "prethrow_base_s": 0.24,
            "prethrow_slope_s_per_m": 0.45,
            "prethrow_min_s": 0.23,
            "prethrow_tol_m": 0.0035,
            "prethrow_guard_ticks": 0,
            "throw_speed_m_s": 0.644,
            "throw_speed_box_m_s": 0.642,
            "throw_speed_round_m_s": 0.648,
            "row2_box_release_y_boost_m": 0.010,
            "row2_round_release_y_boost_m": 0.007,
            "post_open_ticks_round": 13,
            "post_open_ticks_box": 17,
            "return_via_z_m": 0.345,
            "return_up_dy_m": 0.0,
            "return_base_s": 0.22,
            "return_slope_s_per_m": 0.37,
            "return_min_s": 0.21,
            "return_tol_m": 0.0045,
            "return_guard_ticks": 14,
            "settle_row0_s": 1.04,
            "settle_row1_s": 1.14,
            "settle_row2_s": 1.18,
            "settle_box_row0_s": 0.98,
            "settle_box_row1_s": 1.04,
            "settle_box_row2_s": 1.10,
            "settle_round_row0_s": 1.04,
            "settle_round_row1_s": 1.14,
            "settle_round_row2_s": 1.18,
            "min_park_s": 0.13,
        }
    },
    "spline_rocket_v8c": {
        "conveyor_spline": {
            "version": "spline_v8",
            "approach_mode": "cubic_yaw_adaptive",
            "prethrow_mode": "hermite_through",
            "accel_frac": 0.20,
            "approach_clearance_m": 0.039,
            "min_approach_z_m": 0.177,
            "approach_base_s": 0.19,
            "approach_yaw_slope_s_per_rad": 0.070,
            "descend_base_s": 0.24,
            "descend_z_slope_s_per_m": 0.48,
            "close_s": 0.192,
            "thin_round_close_s": 0.245,
            "min_grasp_z_m": 0.1295,
            "clear_lift_z_m": 0.212,
            "clear_lift_s": 0.095,
            "clear_vz_scale": 0.90,
            "throw_runup_m": 0.082,
            "max_y_start_m": -0.050,
            "throw_ramp_ticks": 8,
            "prethrow_base_s": 0.23,
            "prethrow_slope_s_per_m": 0.44,
            "prethrow_min_s": 0.22,
            "prethrow_tol_m": 0.0035,
            "prethrow_guard_ticks": 0,
            "throw_speed_m_s": 0.642,
            "throw_speed_box_m_s": 0.640,
            "throw_speed_round_m_s": 0.648,
            "row2_box_release_y_boost_m": 0.010,
            "row2_round_release_y_boost_m": 0.007,
            "post_open_ticks_round": 13,
            "post_open_ticks_box": 17,
            "return_via_z_m": 0.345,
            "return_up_dy_m": 0.0,
            "return_base_s": 0.215,
            "return_slope_s_per_m": 0.36,
            "return_min_s": 0.205,
            "return_tol_m": 0.0045,
            "return_guard_ticks": 14,
            "settle_row0_s": 1.02,
            "settle_row1_s": 1.12,
            "settle_row2_s": 1.16,
            "settle_box_row0_s": 0.96,
            "settle_box_row1_s": 1.02,
            "settle_box_row2_s": 1.08,
            "settle_round_row0_s": 1.02,
            "settle_round_row1_s": 1.12,
            "settle_round_row2_s": 1.16,
            "min_park_s": 0.13,
        }
    },
}
