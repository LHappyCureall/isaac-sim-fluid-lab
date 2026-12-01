# Droplet impact: fall, spread, sheet rupture, satellite droplets.
# In Isaac Sim: Window > Script Editor > open this file > Run.
# Run it again to replay. The previous droplet is removed first.

import math
import os

import omni.kit.commands
import omni.timeline
import omni.usd
from omni.physx.scripts import physicsUtils, particleUtils
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

# --- knobs -----------------------------------------------------------------
# PhysX PBD cohesion is dimensionless and only starts holding a liquid
# together around 1, at centimeter particle spacing. The built-in water
# preset (0.01) is for a different scene scale and turns into mist here.
# Viscosity keeps the impact from atomizing; surface tension rounds the
# pieces that tear off the rim.
RADIUS = 0.08
DROP_HEIGHT = 0.55
SPACING = 0.008
COHESION = 20.0
SURFACE_TENSION = 5.0
VISCOSITY = 2000.0
ADHESION = 0.0
DAMPING = 0.2
# ---------------------------------------------------------------------------

stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)

# Playback leaves the edit target on the session layer. RemovePrim then
# only deletes the session copy, and the next Run hits "prim already exists".
omni.timeline.get_timeline_interface().stop()


def delete_prim(path):
    path = Sdf.Path(path)
    if not stage.GetPrimAtPath(path).IsValid():
        return
    for layer in (stage.GetRootLayer(), stage.GetSessionLayer()):
        with Usd.EditContext(stage, layer):
            if stage.GetPrimAtPath(path).IsValid():
                stage.RemovePrim(path)

if not stage.GetPrimAtPath("/World"):
    UsdGeom.Xform.Define(stage, "/World")

# Drop any rigid sphere left from the previous scene. A rigid body only
# bounces; it cannot spread or break.
leftovers = []
for prim in stage.Traverse():
    path = prim.GetPath().pathString
    if "/particlePrototype" in path or path.startswith("/World/droplet"):
        continue
    if prim.HasAPI(UsdPhysics.RigidBodyAPI) or (
        prim.IsA(UsdGeom.Sphere) and prim.GetName().lower().startswith("sphere")
    ):
        leftovers.append(path)
for path in leftovers:
    stage.RemovePrim(path)

scene = UsdPhysics.Scene.Define(stage, "/World/physicsScene")
scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0, 0, -1))
scene.CreateGravityMagnitudeAttr().Set(9.81)
physx_scene = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
physx_scene.CreateEnableGPUDynamicsAttr().Set(True)
physx_scene.CreateBroadphaseTypeAttr().Set("GPU")

if not stage.GetPrimAtPath("/World/DistantLight"):
    light = UsdLux.DistantLight.Define(stage, "/World/DistantLight")
    light.CreateIntensityAttr().Set(5000)
    light.AddRotateXYZOp().Set(Gf.Vec3f(-50, 25, 0))

# Reuse the stage ground if one is already there (Create > Ground Plane).
existing_ground = None
for candidate in ("/World/GroundPlane", "/World/groundPlane", "/World/ground"):
    prim = stage.GetPrimAtPath(candidate)
    if prim.IsValid():
        existing_ground = candidate
        break

if existing_ground is None:
    ground_path = physicsUtils.add_ground_plane(
        stage, "/World/ground", "Z", 4.0, Gf.Vec3f(0, 0, 0), Gf.Vec3f(0.16, 0.17, 0.16)
    )
else:
    ground_path = existing_ground
    mesh = stage.GetPrimAtPath(ground_path)
    if mesh.IsValid() and mesh.IsA(UsdGeom.Gprim):
        UsdGeom.Gprim(mesh).CreateDisplayColorAttr().Set([Gf.Vec3f(0.16, 0.17, 0.16)])

for col_path in (ground_path, ground_path + "/CollisionPlane", ground_path + "/CollisionMesh"):
    ground_col = stage.GetPrimAtPath(col_path)
    if ground_col.IsValid() and ground_col.HasAPI(UsdPhysics.CollisionAPI):
        col_api = PhysxSchema.PhysxCollisionAPI.Apply(ground_col)
        col_api.CreateContactOffsetAttr().Set(0.02)
        col_api.CreateRestOffsetAttr().Set(0.0)

fluid_rest = SPACING * 0.5
particle_contact = fluid_rest / 0.6
center = (0.0, 0.0, DROP_HEIGHT)

points = []
n = math.ceil(2 * RADIUS / SPACING)
for i in range(n):
    for j in range(n):
        for k in range(n):
            x = -RADIUS + i * SPACING
            y = -RADIUS + j * SPACING
            z = -RADIUS + k * SPACING
            if x * x + y * y + z * z <= RADIUS * RADIUS:
                points.append(Gf.Vec3f(center[0] + x, center[1] + y, center[2] + z))
print(f"droplet particles: {len(points)}")

system_path = "/World/particleSystem"
delete_prim(system_path)
particleUtils.add_physx_particle_system(
    stage,
    system_path,
    simulation_owner="/World/physicsScene",
    contact_offset=particle_contact + 0.0005,
    rest_offset=particle_contact,
    particle_contact_offset=particle_contact,
    solid_rest_offset=fluid_rest,
    fluid_rest_offset=fluid_rest,
    solver_position_iterations=12,
    enable_ccd=True,
    max_velocity=20.0,
    max_neighborhood=96,
)
particleUtils.add_physx_particle_smoothing(stage, system_path, enabled=True, strength=0.5)
particleUtils.add_physx_particle_anisotropy(stage, system_path, enabled=True, scale=1.5, min=0.6, max=2.0)
particleUtils.add_physx_particle_isosurface(
    stage,
    system_path,
    enabled=True,
    grid_spacing=fluid_rest,
    surface_distance=fluid_rest * 1.5,
    grid_smoothing_radius=fluid_rest * 2.0,
    num_mesh_smoothing_passes=4,
    num_mesh_normal_smoothing_passes=4,
    max_vertices=1000000,
    max_triangles=2000000,
)

material_path = "/World/Looks/Droplet"
delete_prim(material_path)
material = UsdShade.Material.Define(stage, material_path)
shader = UsdShade.Shader.Define(stage, material_path + "/Shader")
shader.CreateIdAttr("UsdPreviewSurface")
shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.35, 0.85, 0.28))
shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.05)
shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.72)
shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.33)
material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
particleUtils.add_pbd_particle_material(
    stage,
    material_path,
    friction=0.2,
    damping=DAMPING,
    viscosity=VISCOSITY,
    surface_tension=SURFACE_TENSION,
    cohesion=COHESION,
    adhesion=ADHESION,
    density=1000.0,
)
particle_system = stage.GetPrimAtPath(system_path)
omni.kit.commands.execute(
    "BindMaterialCommand",
    prim_path=system_path,
    material_path=material_path,
    strength=None,
)

set_path = Sdf.Path("/World/droplet")
delete_prim(set_path)
particle_mass = 1000.0 * (4.0 / 3.0) * math.pi * fluid_rest ** 3
particleUtils.add_physx_particleset_pointinstancer(
    stage,
    set_path,
    Vt.Vec3fArray(points),
    Vt.Vec3fArray([Gf.Vec3f(0, 0, 0)] * len(points)),
    system_path,
    self_collision=True,
    fluid=True,
    particle_group=0,
    particle_mass=particle_mass,
    density=1000.0,
)
proto = UsdGeom.Sphere.Get(stage, set_path.AppendChild("particlePrototype0"))
proto.CreateRadiusAttr().Set(fluid_rest)
proto.CreateDisplayColorAttr().Set([Gf.Vec3f(0.35, 0.85, 0.28)])
omni.kit.commands.execute(
    "BindMaterialCommand",
    prim_path=proto.GetPath(),
    material_path=material_path,
    strength=None,
)
physicsUtils.add_physics_material_to_prim(stage, particle_system, material_path)
physicsUtils.add_physics_material_to_prim(stage, stage.GetPrimAtPath(set_path), material_path)
cohesion_attr = stage.GetPrimAtPath(material_path).GetAttribute("physxPBDMaterial:cohesion").Get()
bound = UsdShade.MaterialBindingAPI(particle_system).GetDirectBinding("physics").GetMaterialPath()
print(f"authored cohesion: {cohesion_attr}  physics binding: {bound}")

cam = UsdGeom.Camera.Define(stage, "/World/SplashCam")
cam.CreateFocalLengthAttr().Set(24)
cam.CreateClippingRangeAttr().Set(Gf.Vec2f(0.05, 100.0))
eye = Gf.Vec3d(0.45, -2.6, 0.9)
target = Gf.Vec3d(0.0, 0.0, 0.32)
up = Gf.Vec3d(0.0, 0.0, 1.0)
view = Gf.Matrix4d()
view.SetLookAt(eye, target, up)
xf = UsdGeom.Xformable(cam.GetPrim())
xf.ClearXformOpOrder()
xf.AddTransformOp().Set(view.GetInverse())

try:
    import omni.kit.viewport.utility as vp_util

    viewport = vp_util.get_active_viewport()
    if viewport is not None:
        viewport.camera_path = "/World/SplashCam"
except Exception as exc:
    print(f"camera switch skipped: {exc}")

timeline = omni.timeline.get_timeline_interface()
timeline.set_current_time(0.0)
timeline.set_end_time(3.0)
timeline.set_looping(False)
# The headless runner steps the timeline itself. In the Script Editor, start playback here.
if os.environ.get("DROPLET_HEADLESS") != "1":
    timeline.play()
print("droplet scene ready")
