"""Apply clear water to the existing Newton crown surface in Isaac Sim.

1. Start Isaac Sim from your installation.
2. Run droplet_milkcrown_newton_surface.py in Window > Script Editor.
3. Open this file in Script Editor and Run. No new simulation is started.
4. Run this file again after rebuilding the scene with the original script.

For a still image, pause the simulation and select RTX Interactive (Path
Tracing) in the viewport. The original script recreates its old material
whenever it rebuilds the scene.
"""

# Neutral transmission gives clear water. For a subtle artistic blue tint,
# try (0.98, 0.995, 1.0). A saturated blue tint resembles colored liquid.
WATER_TINT = (1.0, 1.0, 1.0)
WATER_IOR = 1.333
WATER_ROUGHNESS = 0.01
# OmniGlass "depth" is Volume Absorption Scale, not geometric thickness.
WATER_ABSORPTION_SCALE = 0.001
NEUTRALIZE_DOME_LIGHT = True

SURFACE_PATH = "/World/NewtonCrown/Surface"
MATERIAL_PATH = "/World/Looks/NewtonClearWater"


def apply_water_material():
    import omni.kit.commands
    import omni.usd
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt

    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("Open a stage in Isaac Sim first.")
    surface = UsdGeom.Mesh.Get(stage, SURFACE_PATH)
    if not surface:
        raise RuntimeError(
            "Run droplet_milkcrown_newton_surface.py first; "
            f"the mesh {SURFACE_PATH} does not exist."
        )

    material = UsdShade.Material.Get(stage, MATERIAL_PATH)
    if not material:
        omni.kit.commands.execute(
            "CreateMdlMaterialPrim",
            mtl_url="OmniGlass.mdl",
            mtl_name="OmniGlass",
            mtl_path=MATERIAL_PATH,
        )
        material = UsdShade.Material.Get(stage, MATERIAL_PATH)
    shader = UsdShade.Shader.Get(stage, MATERIAL_PATH + "/Shader")
    if not material or not shader:
        raise RuntimeError("Could not create the OmniGlass water material.")

    shader.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*WATER_TINT)
    )
    shader.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(WATER_IOR)
    shader.CreateInput("frosting_roughness", Sdf.ValueTypeNames.Float).Set(
        WATER_ROUGHNESS
    )
    # The extracted mesh encloses liquid volume, including the round drop.
    shader.CreateInput("thin_walled", Sdf.ValueTypeNames.Bool).Set(False)
    shader.CreateInput("depth", Sdf.ValueTypeNames.Float).Set(
        WATER_ABSORPTION_SCALE
    )
    shader.CreateInput("reflection_color", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(1.0, 1.0, 1.0)
    )
    # Transparency comes from transmission and refraction, not alpha cutout.
    shader.CreateInput("enable_opacity", Sdf.ValueTypeNames.Bool).Set(False)
    shader.CreateInput("cutout_opacity", Sdf.ValueTypeNames.Float).Set(1.0)

    UsdShade.MaterialBindingAPI.Apply(surface.GetPrim()).Bind(material)
    surface.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*WATER_TINT)]))
    surface.CreateDisplayOpacityAttr(Vt.FloatArray([1.0]))

    if NEUTRALIZE_DOME_LIGHT:
        dome = UsdLux.DomeLight.Get(stage, "/World/DomeLight")
        if dome:
            dome.CreateColorAttr().Set(Gf.Vec3f(1.0, 1.0, 1.0))

    print(
        "Clear water applied: OmniGlass, IOR=1.333, roughness=0.01. "
        "For a still image, pause and choose RTX Interactive (Path Tracing). "
        "Reapply this script after running the original scene builder again.",
        flush=True,
    )


if __name__ == "__main__":
    apply_water_material()
