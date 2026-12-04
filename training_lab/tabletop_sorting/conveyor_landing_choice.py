"""Select a lateral throw lane from the visible pile in a destination bin."""
import numpy as np


# Both candidates use the same camera, lanes, release conditions and motion clock.
# Minimum benefit to depart from the scheduled lane, in metres of pile height.
PROFILES = {
    "lowest": {"min_gain_m": .003},
    "conservative": {"min_gain_m": .012},
}

CAMERA_XYZ = (.455, .171, .78)
BIN_FLOOR_M = .106
PATCH_RADIUS_M = .023


def attach_bin_camera(rig):
    """The station camera's synchronized Replicator step also renders this product."""
    if getattr(rig, "landing_sensor", None) is not None:
        return
    from isaacsim.sensors.experimental.rtx import CameraSensor
    from pxr import Gf, UsdGeom

    path = "/World/ConveyorLandingDepth"
    camera = UsdGeom.Camera.Define(rig.stage_context.get_stage(), path)
    camera.CreateHorizontalApertureAttr(20.)
    camera.CreateVerticalApertureAttr(12.)
    camera.CreateFocalLengthAttr(20.)
    camera.CreateClippingRangeAttr((.02, 2.))
    camera.MakeMatrixXform().Set(Gf.Matrix4d().SetTranslate(Gf.Vec3d(*CAMERA_XYZ)))
    rig.landing_sensor = CameraSensor(path, resolution=(144, 240),
                                      annotators=["distance_to_image_plane"])


def expected_y(kind, mode, throw_height):
    """Rounded median final Y per brisk throw setting on the two previous development orders."""
    if kind == "round":
        return .104 if mode == "thin_round" else .138
    row = min(range(3), key=lambda r: abs(throw_height - (.280, .292, .305)[r]))
    return ((.135, .116, .155) if mode == "thick_box" else (.139, .143, .167))[row]


def choose_lane(depth, kind, bin_xy, mode, throw_height, scheduled, profile):
    """World-space footprints from image-plane depth, with occlusion/coverage checks."""
    if depth.ndim != 2 or depth.shape != (144, 240):
        raise ValueError(f"Unexpected landing camera depth shape: {depth.shape}")
    height, width = depth.shape
    cx, cy, cz = CAMERA_XYZ
    bx, by = bin_xy
    aim_y = expected_y(kind, mode, throw_height)
    v, u = np.ogrid[:height, :width]
    valid = np.isfinite(depth) & (depth >= cz-.235) & (depth <= cz-BIN_FLOOR_M+.004)
    d = np.where(valid, depth, 0.)
    x = cx + (u+.5-width/2)*d/width
    y = cy - (v+.5-height/2)*d/width
    z = cz-d
    minimum_pixels = int(.58*np.pi*(PATCH_RADIUS_M*width/(cz-BIN_FLOOR_M))**2)
    def cost(lane):
        patch = valid & ((x-bx-lane)**2 + (y-aim_y)**2 <= PATCH_RADIUS_M**2)
        values = z[patch] - BIN_FLOOR_M
        if values.size < minimum_pixels:
            return None
        return float(np.mean(np.maximum(0., values))*.5 + np.quantile(values, .85)*.5)

    scheduled_height = cost(scheduled)
    measurements = []
    for lane in dict.fromkeys((scheduled, -.050, -.025, 0., .025, .050)):
        # Avoid putting the measured footprint through a curved side wall.
        if kind == "round" and np.hypot(lane, aim_y-by) + PATCH_RADIUS_M > .092:
            continue
        pile = cost(lane)
        if pile is not None:
            measurements.append((lane, pile))
    if not measurements:
        return scheduled, {"visible": False, "used": False, "expected_y_m": aim_y}
    lowest, lowest_height = min(measurements, key=lambda pair: (pair[1], abs(pair[0]-scheduled)))
    allowed = any(lane == scheduled for lane, _ in measurements)
    use = profile is not None and (not allowed or scheduled_height-lowest_height >= profile["min_gain_m"])
    lane = lowest if use else scheduled
    return lane, {"visible": True, "used": bool(use and lane != scheduled), "expected_y_m": aim_y,
                  "scheduled_height_m": scheduled_height, "lowest_height_m": lowest_height,
                  "valid_lanes": len(measurements), "lowest_lane_m": lowest}


def measure_landing(rig, kind, bin_xy, mode, throw_height, scheduled, profile):
    depth, _ = rig.landing_sensor.get_data("distance_to_image_plane")
    if depth is None:
        raise RuntimeError("Destination camera has no synchronized depth after station acquisition")
    return choose_lane(depth.numpy().squeeze(), kind, bin_xy, mode, throw_height, scheduled, profile)
