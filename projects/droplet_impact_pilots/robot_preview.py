# Load three official robots and write stills. Does not touch the open GUI kit.
import os

from isaacsim import SimulationApp

simulation_app = SimulationApp(
    {
        "headless": True,
        "width": 1280,
        "height": 720,
        "renderer": "RaytracedLighting",
        "anti_aliasing": 0,
        "extra_args": ["--/exts/omni.services.transport.server.http/port=8222"],
    }
)

import carb
import omni.usd
from isaacsim.storage.native import get_assets_root_path
from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from pathlib import Path
OUT = str(Path(__file__).resolve().parents[2] / "droplet_out/robots")
os.makedirs(OUT, exist_ok=True)

# Paths are the ones shipped with Isaac Sim 6. Left to right in the lineup.
ROBOTS = [
    ("Franka", "/Isaac/Robots_Multiphysics/FrankaRobotics/FrankaPanda/franka/franka.usda", -2.0),
    ("Spot", "/Isaac/Robots_Multiphysics/BostonDynamics/spot/spot.usda", 0.0),
    ("G1", "/Isaac/Robots/Unitree/G1/g1.usd", 2.0),
]


def look_at(prim, eye, target):
    eye_v = Gf.Vec3d(*eye)
    target_v = Gf.Vec3d(*target)
    forward = (target_v - eye_v).GetNormalized()
    up = Gf.Vec3d(0.0, 0.0, 1.0)
    right = Gf.Cross(forward, up).GetNormalized()
    true_up = Gf.Cross(right, forward).GetNormalized()
    matrix = Gf.Matrix4d(
        right[0], right[1], right[2], 0.0,
        true_up[0], true_up[1], true_up[2], 0.0,
        -forward[0], -forward[1], -forward[2], 0.0,
        eye_v[0], eye_v[1], eye_v[2], 1.0,
    )
    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    xform.AddTransformOp().Set(matrix)


for _ in range(8):
    simulation_app.update()

stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)

assets_root = get_assets_root_path()
print(f"assets root: {assets_root}", flush=True)
if not assets_root:
    raise SystemExit("assets root missing")

dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
dome.CreateIntensityAttr(900.0)
sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
sun.CreateIntensityAttr(2500.0)
sun.CreateAngleAttr(2.0)
UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-50.0, 25.0, 0.0))

ground = UsdGeom.Cube.Define(stage, "/World/Ground")
ground.CreateSizeAttr(1.0)
ground.AddScaleOp().Set(Gf.Vec3f(12.0, 8.0, 0.04))
ground.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.02))
material = UsdShade.Material.Define(stage, "/World/Looks/Ground")
shader = UsdShade.Shader.Define(stage, "/World/Looks/Ground/Shader")
shader.CreateIdAttr("UsdPreviewSurface")
shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.22, 0.23, 0.25))
shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
UsdShade.MaterialBindingAPI(ground.GetPrim()).Bind(material)

settings = carb.settings.get_settings()
settings.set("/app/viewport/grid/enabled", False)
settings.set("/persistent/app/viewport/grid/enabled", False)

for name, relative, x in ROBOTS:
    # The asset root already owns xformOp:translate, so the offset lives on a parent.
    mount = UsdGeom.Xform.Define(stage, f"/World/{name}")
    mount.AddTranslateOp().Set(Gf.Vec3d(x, 0.0, 0.0))
    asset = stage.DefinePrim(f"/World/{name}/Asset", "Xform")
    asset.GetReferences().AddReference(assets_root + relative)
    print(f"referenced {name} {relative}", flush=True)

camera = UsdGeom.Camera.Define(stage, "/World/Cam")
camera.CreateFocalLengthAttr(24.0)
viewport = get_active_viewport()
if viewport is not None:
    viewport.camera_path = "/World/Cam"

# Payloads stream in over several updates. Wait until each robot has children.
for tick in range(240):
    simulation_app.update()
    if tick % 30 == 29:
        loaded = []
        for name, _, _ in ROBOTS:
            prim = stage.GetPrimAtPath(f"/World/{name}/Asset")
            loaded.append(f"{name}:{len(prim.GetChildren())}")
        print(f"tick {tick + 1} " + " ".join(loaded), flush=True)

# These assets keep their origin on the body, so the feet start below the floor.
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
for name, _, x in ROBOTS:
    prim = stage.GetPrimAtPath(f"/World/{name}")
    bound = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    lift = 0.0 if bound.IsEmpty() else -bound.GetMin()[2]
    UsdGeom.Xformable(prim).GetOrderedXformOps()[0].Set(Gf.Vec3d(x, 0.0, lift))
    print(f"lift {name} {lift:.3f} m", flush=True)


def frame_prims(prims, name):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    box = Gf.Range3d()
    for prim in prims:
        bound = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if not bound.IsEmpty():
            box.UnionWith(bound)
    if box.IsEmpty():
        print(f"empty bounds for {name}", flush=True)
        return
    center = box.GetMidpoint()
    size = box.GetSize()
    radius = max(size[0], size[1], size[2], 0.4)
    print(
        f"bounds {name} center=({center[0]:.2f},{center[1]:.2f},{center[2]:.2f}) "
        f"size=({size[0]:.2f},{size[1]:.2f},{size[2]:.2f})",
        flush=True,
    )
    eye = (center[0] + radius * 0.9, center[1] - radius * 1.6, center[2] + radius * 0.45)
    target = (center[0], center[1], center[2])
    look_at(camera.GetPrim(), eye, target)


shots = [
    ("lineup", [f"/World/{name}" for name, _, _ in ROBOTS]),
    ("franka", ["/World/Franka"]),
    ("spot", ["/World/Spot"]),
    ("g1", ["/World/G1"]),
]
for name, paths in shots:
    frame_prims([stage.GetPrimAtPath(path) for path in paths], name)
    for _ in range(12):
        simulation_app.update()
    frame_path = os.path.join(OUT, f"{name}.png")
    if viewport is not None:
        capture_viewport_to_file(viewport, frame_path)
        for _ in range(10):
            simulation_app.update()
    print(f"wrote {frame_path}", flush=True)

print("preview finished", flush=True)
simulation_app.close()
