"""Build the stage whose three reefs are redrawn every time Isaac Sim opens it."""
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

OUT = ROOT / "droplet_out/cable_lay_gully/reef_random_001"
SCRIPT = HERE / "random_reefs_on_open.py"


def sand(x, y):
    return 0.04 * math.sin(x / 5.0) * math.cos(y / 3.0)


def main():
    from train_target_volume_policy import configure_sdk
    configure_sdk()
    import add_g1
    from train_reef_robot import _hold_at
    add_g1.bootstrap()
    from lab_paths import require_isaac_sim_root
    schema = next((require_isaac_sim_root() / "extscache").glob("omni.usd.schema.omniscripting-*"))
    os.add_dll_directory(str(schema / "bin"))
    os.environ["PXR_PLUGINPATH_NAME"] = os.pathsep.join(
        item for item in (os.environ.get("PXR_PLUGINPATH_NAME", ""), str(schema / "plugins" / "omniScriptingSchema" / "resources")) if item)
    sys.path.insert(0, str(schema))
    from pxr import Gf, Plug, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt
    import OmniScriptingSchema
    Plug.Registry().RegisterPlugins(str(schema / "plugins" / "omniScriptingSchema" / "resources"))

    dest = OUT / "h1_random_open.usdc"
    if dest.exists():
        dest.unlink()
    stage = Usd.Stage.CreateNew(str(dest))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetTimeCodesPerSecond(60)
    stage.SetFramesPerSecond(60)
    frames = list(range(6, 2101, 6))
    stage.SetStartTimeCode(frames[0])
    stage.SetEndTimeCode(frames[-1])
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())

    def material(name, color):
        mat = UsdShade.Material.Define(stage, "/World/Materials/" + name)
        surf = UsdShade.Shader.Define(stage, str(mat.GetPath()) + "/Shader")
        surf.CreateIdAttr("UsdPreviewSurface")
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
        mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
        return mat

    sand_mat = material("Sand", (0.45, 0.40, 0.30))
    rock_mat = material("Rock", (0.32, 0.30, 0.28))
    route_mat = material("Route", (0.05, 0.18, 0.16))
    xs = [(-20.0 + 40.0 * i / 160.0) for i in range(161)]
    ys = [(-6.0 + 12.0 * j / 48.0) for j in range(49)]
    points = [Gf.Vec3f(x, y, sand(x, y)) for y in ys for x in xs]
    counts = []
    indices = []
    nx = len(xs)
    for j in range(len(ys) - 1):
        for i in range(nx - 1):
            a = j * nx + i
            indices.extend((a, a + 1, a + nx, a, a + nx, a + nx + 1))
            counts.append(3)
            counts.append(3)
    mesh = UsdGeom.Mesh.Define(stage, "/World/Seabed")
    mesh.CreatePointsAttr(Vt.Vec3fArray(points))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(indices))
    UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(sand_mat)

    reefs = UsdGeom.Xform.Define(stage, "/World/Reefs")
    sole, _height = add_g1.foot_drop()
    reefs.GetPrim().SetCustomData({"sole": float(sole)})
    for index, (x, y) in enumerate(((-3.7, 0.37), (-1.3, -0.07), (1.8, 0.03))):
        reef = UsdGeom.Sphere.Define(stage, f"/World/Reefs/Reef{index}")
        reef.CreateRadiusAttr(0.55)
        reef.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(x, y, 0.28))
        reef.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(1.0, 1.0, 0.55))
        UsdShade.MaterialBindingAPI(reef.GetPrim()).Bind(rock_mat)
    relative_script = Path(os.path.relpath(SCRIPT, dest.parent)).as_posix()
    OmniScriptingSchema.OmniScriptingAPI.Apply(reefs.GetPrim())
    scripts = reefs.GetPrim().GetAttribute("omni:scripting:scripts")
    if not scripts:
        scripts = reefs.GetPrim().CreateAttribute("omni:scripting:scripts", Sdf.ValueTypeNames.AssetArray, True)
    scripts.Set(Sdf.AssetPathArray([Sdf.AssetPath(relative_script)]))

    route = UsdGeom.BasisCurves.Define(stage, "/World/Route")
    route.CreateTypeAttr(UsdGeom.Tokens.linear)
    route.CreateWidthsAttr(Vt.FloatArray([0.04]))
    route.SetWidthsInterpolation(UsdGeom.Tokens.constant)
    route.CreateCurveVertexCountsAttr(Vt.IntArray([2]))
    route.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(-7, 0, 0.08), Gf.Vec3f(6.2, 0, 0.08)]))
    UsdShade.MaterialBindingAPI(route.GetPrim()).Bind(route_mat)

    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun.CreateIntensityAttr(2500.0)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(-50.0, 0.0, 20.0))

    carrier = UsdGeom.Xform.Define(stage, "/World/UnitreeH1")
    translate = carrier.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
    carrier.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1.0, 0.0, 0.0, 0.0))
    for frame in frames:
        x = min(6.2, -7.0 + 0.45 * (frame / 60.0))
        translate.Set(Gf.Vec3d(x - 0.40, 0.0, sand(x, 0.0) + 0.02 - sole - add_g1.CROUCH), frame)
    robot = stage.DefinePrim(add_g1.ROBOT)
    robot.GetReferences().AddReference(Path(os.path.relpath(add_g1.h1_usd(), dest.parent)).as_posix())
    robot.GetVariantSet("Physics").SetVariantSelection("None")
    robot.GetVariantSet("Hands").SetVariantSelection("H1_Hands")
    stage.Load()
    add_g1.silence_physics(stage)
    add_g1.walk(stage, frames)
    grip_z = 0.85 - 0.02 + sole + add_g1.CROUCH
    _hold_at(stage, frames, grip_z)

    camera = UsdGeom.Camera.Define(stage, "/World/H1Camera")
    camera.CreateFocalLengthAttr(18.0)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.1, 200.0))
    eye = Gf.Vec3d(0.0, -16.0, 9.0)
    camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, Gf.Vec3d(0, 0, 0), Gf.Vec3d(0, 0, 1)).GetInverse())
    stage.GetRootLayer().customLayerData = {"cameraSettings": {"boundCamera": "/OmniverseKit_Persp"}}
    stage.GetRootLayer().Save()
    print("wrote", dest, "script", relative_script, flush=True)


if __name__ == "__main__":
    main()
