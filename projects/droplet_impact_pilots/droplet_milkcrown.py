# Milk crown: the same liquid as the falling drop, spread as a thin film.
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
# Lengths are meters, Z is up. Drop and film share one liquid.
# The five liquid numbers are PBD solver coefficients, not SI water.
# Free fall: the drop starts at rest above the center and gravity does the rest.
# For an oblique hit, set DROP_X left of center and give IMPACT_VX a sideways speed.
# Yokoi, J. Sci. Comput. 35, 372 (2008), Fig. 15: milk, drop diameter 5.33 mm,
# film 1 mm (depth / diameter = 0.19), impact 2 m/s, We = 426. The rim breaks
# into many small droplets. A 5 mm particle cannot be a 5 mm drop, so the
# ratio and the impact speed are matched.
RADIUS = 0.1             # drop radius, meters. Center height is DROP_HEIGHT
DROP_HEIGHT = 0.35       # fall of about 0.20 m. Impact speed is about 2 m/s
DROP_X = 0.0             # 0 keeps the drop on the axis of the cup
IMPACT_VX = 0.0          # horizontal speed. 0 is free fall, not a sideways hit
IMPACT_VZ = 0.0          # extra downward speed. 0 means gravity alone
SPACING = 0.005          # particle spacing, meters. This is the precision.
                         # 0.004 is 4 mm. 0.003 is finer. 0.002 is about 8 times
                         # more particles and is the practical limit for this cup.
                         # Below 0.002 the scene usually becomes too slow.
                         # The same COHESION and VISCOSITY feel thicker at a
                         # smaller spacing, so the splash may clump more.
SPHERE_SCALE = 1.15      # drawn ball radius is SPACING * 0.5 * SPHERE_SCALE.
                         # This only changes how big each dot looks. It does
                         # not make the simulation more accurate. Keep it
                         # between 1.0 and 1.3 so the dots match the liquid.
CUP_INNER_RADIUS = 0.4  # inner radius of the glass, meters
CUP_THICKNESS = 0.008    # visible glass thickness. The hidden collider is thicker
CUP_FLOOR = 0.001        # inner floor height. The water starts just above this
CUP_HEIGHT = 0.48        # wall height. The rim is at CUP_FLOOR + CUP_HEIGHT
FILM_DEPTH = 0.038       # 3.8 cm. Depth / drop diameter = 0.19, the 1 mm milk layer
                         # on a 5.33 mm drop. Do not use a layer count.
COHESION = 5.0           # holds the drop together in the air, lets the rim break
SURFACE_TENSION = 4.0    # pinches the rim into droplets, as in the milk crown
VISCOSITY = 80         # milk is only a little thicker than water
ADHESION = 0.0           # the film is free liquid, not a wetting wall
DAMPING = 0.006          # velocity decay. Kept low so the spray is not killed
# RGB, each channel 0 to 1. The glass is pale, so a near-white liquid hides
# the small droplets. Copy one line over LIQUID_COLOR and DROPLET_COLOR:
#   milk       (0.96, 0.96, 0.93)  (0.90, 0.90, 0.86)   fades into the glass
#   sky blue   (0.25, 0.55, 0.92)  (0.12, 0.38, 0.88)   reads clearly on the cup
#   deep blue  (0.12, 0.32, 0.72)  (0.06, 0.18, 0.55)
#   tea        (0.86, 0.52, 0.16)  (0.62, 0.32, 0.08)
#   juice      (0.95, 0.45, 0.12)  (0.75, 0.22, 0.05)
#   green      (0.20, 0.62, 0.38)  (0.08, 0.42, 0.22)
LIQUID_COLOR = (0.20, 0.62, 0.38)  # white (0.96, 0.96, 0.93)   # (0.25, 0.55, 0.92) blue    # pool and the surface of the falling drop
DROPLET_COLOR = (0.20, 0.62, 0.38)   #(0.96, 0.96, 0.93)  # (0.25, 0.55, 0.92)   # (0.12, 0.38, 0.88)   # small spheres. Darker so they stand out

VIEW = "side"            # side, front, high, close, or top. See the list below the knobs.
# ---------------------------------------------------------------------------

# viewpoint: focal length, eye, target, up. Z is up.
#   side   three-quarter view of the whole cup
#   front  straight on, from the front
#   high   from above and to the side, so the surface and the rim are both visible
#   close  near the rim, for the droplets
#   top    bird's eye, straight down
VIEWS = {
    "side": (28, (1.15, -1.55, 1.05), (0.0, 0.0, 0.16), (0.0, 0.0, 1.0)),
    "front": (28, (0.0, -2.10, 0.55), (0.0, 0.0, 0.20), (0.0, 0.0, 1.0)),
    "high": (26, (0.85, -1.15, 1.55), (0.0, 0.0, 0.12), (0.0, 0.0, 1.0)),
    "close": (35, (0.48, -0.62, 0.48), (0.0, 0.0, 0.16), (0.0, 0.0, 1.0)),
    "top": (22, (0.0, -0.02, 2.20), (0.0, 0.0, 0.05), (0.0, 1.0, 0.0)),
}

stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)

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
# A coarse step resolves the impact in one sweep and shoves the sheet
# toward whichever particles the solver visits last.
physx_scene.CreateTimeStepsPerSecondAttr().Set(180)

def _aim_light(light, rotate_xyz):
    xform = UsdGeom.Xformable(light.GetPrim())
    rotate = xform.GetOrderedXformOps()
    if rotate:
        rotate[0].Set(Gf.Vec3f(*rotate_xyz))
    else:
        xform.AddRotateXYZOp().Set(Gf.Vec3f(*rotate_xyz))


# One sun plus a sky fill. A single distant light leaves the shaded side
# pure black, and the clear glass was still casting a solid shadow.
sun = UsdLux.DistantLight.Define(stage, "/World/DistantLight")
sun.CreateIntensityAttr().Set(2200)
sun.CreateAngleAttr().Set(6.0)
sun.CreateColorAttr().Set(Gf.Vec3f(1.0, 0.98, 0.95))
_aim_light(sun, (-48, 30, 0))

fill = UsdLux.DistantLight.Define(stage, "/World/FillLight")
fill.CreateIntensityAttr().Set(700)
fill.CreateAngleAttr().Set(12.0)
fill.CreateColorAttr().Set(Gf.Vec3f(0.82, 0.88, 0.95))
_aim_light(fill, (-25, -140, 0))

dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
dome.CreateIntensityAttr().Set(900)
dome.CreateColorAttr().Set(Gf.Vec3f(0.86, 0.90, 0.94))

existing_ground = None
for candidate in ("/World/GroundPlane", "/World/groundPlane", "/World/ground"):
    prim = stage.GetPrimAtPath(candidate)
    if prim.IsValid():
        existing_ground = candidate
        break

TABLE_COLOR = Gf.Vec3f(0.45, 0.28, 0.14)
if existing_ground is None:
    ground_path = physicsUtils.add_ground_plane(
        stage, "/World/ground", "Z", 4.0, Gf.Vec3f(0, 0, 0), TABLE_COLOR
    )
else:
    ground_path = existing_ground

table_mat = "/World/Looks/Table"
delete_prim(table_mat)
omni.kit.commands.execute(
    "CreateMdlMaterialPrim",
    mtl_url="OmniPBR.mdl",
    mtl_name="OmniPBR",
    mtl_path=table_mat,
)
table_shader = UsdShade.Shader.Get(stage, table_mat + "/Shader")
table_shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(TABLE_COLOR)
table_shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.55)
table_material = UsdShade.Material.Get(stage, table_mat)
ground_root = stage.GetPrimAtPath(ground_path)
for prim in Usd.PrimRange(ground_root):
    if not prim.IsA(UsdGeom.Gprim):
        continue
    UsdGeom.Gprim(prim).CreateDisplayColorAttr().Set([TABLE_COLOR])
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(table_material)

for col_path in (ground_path, ground_path + "/CollisionPlane", ground_path + "/CollisionMesh"):
    ground_col = stage.GetPrimAtPath(col_path)
    if ground_col.IsValid() and ground_col.HasAPI(UsdPhysics.CollisionAPI):
        col_api = PhysxSchema.PhysxCollisionAPI.Apply(ground_col)
        col_api.CreateContactOffsetAttr().Set(0.005)
        col_api.CreateRestOffsetAttr().Set(0.0)

# Stay just outside the wall contact shell so the pool is born in the cup,
# not inside the wall, and not as a free column with a gap around it.
FILM_RADIUS = CUP_INNER_RADIUS - 0.024


def _ring(radius, z, segments):
    points = []
    for i in range(segments):
        angle = 2.0 * math.pi * i / segments
        points.append(Gf.Vec3f(radius * math.cos(angle), radius * math.sin(angle), z))
    return points


def _add_mesh(path, points, face_counts, face_indices):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray(points))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(face_counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(face_indices))
    mesh.CreateDoubleSidedAttr(True)
    return mesh


def _quad(faces, counts, a, b, c, d):
    faces.extend((a, b, c, d))
    counts.append(4)


def _hide_collider(prim, contact_offset=0.02):
    api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    api.CreateContactOffsetAttr().Set(contact_offset)
    api.CreateRestOffsetAttr().Set(0.0)
    UsdGeom.Imageable(prim).CreatePurposeAttr().Set(UsdGeom.Tokens.proxy)
    UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
        "doNotCastShadows", Sdf.ValueTypeNames.Bool
    ).Set(True)


def build_cup():
    delete_prim("/World/Cup")
    UsdGeom.Xform.Define(stage, "/World/Cup")
    segments = 64
    inner_r = CUP_INNER_RADIUS
    outer_r = inner_r + CUP_THICKNESS
    floor_z = CUP_FLOOR
    rim_z = CUP_FLOOR + CUP_HEIGHT

    outer_bottom = _ring(outer_r, 0.0, segments)
    outer_top = _ring(outer_r, rim_z, segments)
    inner_top = _ring(inner_r, rim_z, segments)
    inner_bottom = _ring(inner_r, floor_z, segments)
    glass_points = outer_bottom + outer_top + inner_top + inner_bottom
    glass_points.append(Gf.Vec3f(0.0, 0.0, 0.0))
    glass_points.append(Gf.Vec3f(0.0, 0.0, floor_z))
    bottom_center = len(glass_points) - 2
    floor_center = len(glass_points) - 1

    faces = []
    counts = []
    for i in range(segments):
        j = (i + 1) % segments
        _quad(faces, counts, i, j, segments + j, segments + i)
        _quad(faces, counts, segments + i, segments + j, 2 * segments + j, 2 * segments + i)
        _quad(faces, counts, 2 * segments + i, 2 * segments + j, 3 * segments + j, 3 * segments + i)
        _quad(faces, counts, 3 * segments + j, 3 * segments + i, i, j)
        faces.extend((bottom_center, j, i))
        counts.append(3)
        faces.extend((floor_center, 3 * segments + i, 3 * segments + j))
        counts.append(3)

    glass = _add_mesh("/World/Cup/Glass", glass_points, counts, faces)
    glass.CreateSubdivisionSchemeAttr("none")
    normals = []
    for i in range(segments):
        angle = 2.0 * math.pi * i / segments
        outward = Gf.Vec3f(math.cos(angle), math.sin(angle), 0.0)
        normals.append(outward)
    normals.extend(normals[:segments])
    normals.extend([Gf.Vec3f(-n[0], -n[1], 0.0) for n in normals[:segments]])
    normals.extend(normals[2 * segments : 3 * segments])
    normals.append(Gf.Vec3f(0.0, 0.0, -1.0))
    normals.append(Gf.Vec3f(0.0, 0.0, 1.0))
    glass.CreateNormalsAttr(Vt.Vec3fArray(normals))
    glass.SetNormalsInterpolation(UsdGeom.Tokens.vertex)

    # Guide-purpose shapes are skipped by the particle collider.
    # Thick floor: a fast impact steps farther than a thin box, and the
    # particles were tunneling out through the bottom.
    floor_thickness = 0.30
    floor = physicsUtils.add_collider_box(
        stage,
        "/World/Cup/Floor",
        size=Gf.Vec3f(inner_r * 2.4, inner_r * 2.4, floor_thickness),
        position=Gf.Vec3f(0.0, 0.0, floor_z - floor_thickness * 0.5),
        color=Gf.Vec3f(0.85, 0.9, 0.92),
    )
    _hide_collider(floor, 0.01)
    wall_count = 36
    wall_thickness = 0.05
    wall_radii = []
    for i in range(wall_count):
        theta = 2.0 * math.pi * i / wall_count
        center_r = inner_r + wall_thickness * 0.5
        chord = 2.0 * inner_r * math.tan(math.pi / wall_count) * 1.08
        position = Gf.Vec3f(
            center_r * math.cos(theta),
            center_r * math.sin(theta),
            floor_z + CUP_HEIGHT * 0.5,
        )
        spin = Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), math.degrees(theta)).GetQuat()
        quat = Gf.Quatf(spin.GetReal(), Gf.Vec3f(spin.GetImaginary()))
        wall = physicsUtils.add_collider_box(
            stage,
            f"/World/Cup/Wall_{i}",
            size=Gf.Vec3f(wall_thickness, chord, CUP_HEIGHT),
            position=position,
            orientation=quat,
            color=Gf.Vec3f(0.6, 0.6, 0.6),
        )
        _hide_collider(wall)
        world = UsdGeom.Xformable(wall).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        inner = world.Transform(Gf.Vec3d(-0.5, 0.0, 0.0))
        wall_radii.append(math.hypot(inner[0], inner[1]))
    print(
        f"wall inner radius min={min(wall_radii):.4f} max={max(wall_radii):.4f}",
        flush=True,
    )

    glass_mat = "/World/Looks/Glass"
    delete_prim(glass_mat)
    omni.kit.commands.execute(
        "CreateMdlMaterialPrim",
        mtl_url="OmniPBR.mdl",
        mtl_name="OmniPBR",
        mtl_path=glass_mat,
    )
    shader = UsdShade.Shader.Get(stage, glass_mat + "/Shader")
    # A pale diffuse color is the frosted look. Clear glass has no body
    # color, only a sharp reflection on the rim. opacity_constant is how
    # solid that reflection is: 0 disappears, higher turns milky again.
    shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
    shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("specular_level", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("enable_opacity", Sdf.ValueTypeNames.Bool).Set(True)
    shader.CreateInput("opacity_constant", Sdf.ValueTypeNames.Float).Set(0.04)
    UsdShade.MaterialBindingAPI.Apply(glass.GetPrim()).Bind(
        UsdShade.Material.Get(stage, glass_mat)
    )
    UsdGeom.PrimvarsAPI(glass.GetPrim()).CreatePrimvar(
        "doNotCastShadows", Sdf.ValueTypeNames.Bool
    ).Set(True)


build_cup()

fluid_rest = SPACING * 0.5
particle_contact = fluid_rest / 0.6
liquid_color = Gf.Vec3f(*LIQUID_COLOR)
droplet_color = Gf.Vec3f(*DROPLET_COLOR)

def _mirror_disk(radius):
    # Four mirrored copies of every particle. The splash then has no side
    # to fall toward: a particle on the left is matched on the right.
    if radius < 0.0:
        return []
    n = int(math.floor(radius / SPACING + 1e-9))
    points = []
    limit = radius * radius
    for j in range(n + 1):
        y = j * SPACING
        for i in range(n + 1):
            x = i * SPACING
            if x * x + y * y > limit:
                continue
            xs = (0.0,) if i == 0 else (x, -x)
            ys = (0.0,) if j == 0 else (y, -y)
            for sx in xs:
                for sy in ys:
                    points.append((sx, sy))
    return points


def _mirror_order(points):
    # Hand the solver a particle and its three mirrors together, so a
    # sequential pass cannot shove the liquid toward the last index.
    pending = {}
    for point in points:
        key = (round(float(point[0]), 5), round(float(point[1]), 5), round(float(point[2]), 5))
        pending[key] = point
    ordered = []
    for key in list(pending):
        if key not in pending:
            continue
        x, y, z = key
        for mx, my in ((x, y), (-x, y), (-x, -y), (x, -y)):
            mirror = (round(mx, 5), round(my, 5), z)
            if mirror in pending:
                ordered.append(pending.pop(mirror))
    return ordered


drop_points = []
k_max = int(math.floor(RADIUS / SPACING + 1e-6))
for k in range(-k_max, k_max + 1):
    z = k * SPACING
    slice_r = math.sqrt(max(RADIUS * RADIUS - z * z, 0.0))
    for x, y in _mirror_disk(slice_r):
        drop_points.append(Gf.Vec3f(x + DROP_X, y, DROP_HEIGHT + z))

# Stack the water on the floor. Depth is FILM_DEPTH, not an arbitrary layer count.
film_points = []
base_z = CUP_FLOOR + 0.014
drop_bottom = DROP_HEIGHT - RADIUS
max_top = min(CUP_FLOOR + CUP_HEIGHT - 0.03, drop_bottom - 0.05)
film_layers = max(1, int(round(FILM_DEPTH / SPACING)))
if base_z + (film_layers - 1) * SPACING > max_top:
    film_layers = max(1, int((max_top - base_z) / SPACING) + 1)
    print(f"film depth reduced so the water stays below the drop, layers={film_layers}")
film_xy = _mirror_disk(FILM_RADIUS)
for layer in range(film_layers):
    z = base_z + layer * SPACING
    for x, y in film_xy:
        film_points.append(Gf.Vec3f(x, y, z))

points = _mirror_order(drop_points + film_points)
film_top = base_z + film_layers * SPACING
drop_velocity = Gf.Vec3f(IMPACT_VX, 0.0, IMPACT_VZ)
velocities = [
    drop_velocity if point[2] > film_top + 0.02 else Gf.Vec3f(0.0, 0.0, 0.0)
    for point in points
]
print(
    f"oblique impact  vx={IMPACT_VX:.2f} m/s  vz={IMPACT_VZ:.2f} m/s  "
    f"from x={DROP_X:.2f}",
    flush=True,
)
print(f"droplet particles: {len(drop_points)}")
print(
    f"film particles: {len(film_points)}  layers: {film_layers}  "
    f"depth={film_layers * SPACING:.3f}m"
)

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
    solver_position_iterations=4,
    enable_ccd=True,
    max_velocity=20.0,
    max_neighborhood=96,
    wind=Gf.Vec3f(0.0, 0.0, 0.0),
)
particleUtils.add_physx_particle_smoothing(stage, system_path, enabled=False, strength=0.0)
# Smoothing is off on purpose. With it on, the sheet is pushed to one side
# of the cup and the crown collapses into a single jet.
particleUtils.add_physx_particle_anisotropy(stage, system_path, enabled=True, scale=1.5, min=0.6, max=2.0)
particleUtils.add_physx_particle_isosurface(
    stage,
    system_path,
    enabled=True,
    grid_spacing=fluid_rest * 1.25,
    surface_distance=fluid_rest * 1.6,
    grid_smoothing_radius=fluid_rest * 3.0,
    num_mesh_smoothing_passes=6,
    num_mesh_normal_smoothing_passes=4,
    max_vertices=1000000,
    max_triangles=2000000,
)

material_path = "/World/Looks/Droplet"
delete_prim(material_path)
omni.kit.commands.execute(
    "CreateMdlMaterialPrim",
    mtl_url="OmniPBR.mdl",
    mtl_name="OmniPBR",
    mtl_path=material_path,
)
shader = UsdShade.Shader.Get(stage, material_path + "/Shader")
shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(liquid_color)
shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.02)
shader.CreateInput("enable_opacity", Sdf.ValueTypeNames.Bool).Set(True)
shader.CreateInput("opacity_constant", Sdf.ValueTypeNames.Float).Set(0.9)
particleUtils.add_pbd_particle_material(
    stage,
    material_path,
    friction=0.15,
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
    Vt.Vec3fArray(velocities),
    system_path,
    self_collision=True,
    fluid=True,
    particle_group=0,
    particle_mass=particle_mass,
    density=1000.0,
)
proto = UsdGeom.Sphere.Get(stage, set_path.AppendChild("particlePrototype0"))
proto.CreateRadiusAttr().Set(fluid_rest * SPHERE_SCALE)
proto.CreateDisplayColorAttr().Set([droplet_color])
# Drawn small, so a clump reads as the liquid surface and a separated
# particle still shows up as a droplet. Its own material, so DROPLET_COLOR
# can differ from the pool.
sphere_mat = "/World/Looks/DropletSpheres"
delete_prim(sphere_mat)
omni.kit.commands.execute(
    "CreateMdlMaterialPrim",
    mtl_url="OmniPBR.mdl",
    mtl_name="OmniPBR",
    mtl_path=sphere_mat,
)
sphere_shader = UsdShade.Shader.Get(stage, sphere_mat + "/Shader")
sphere_shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(droplet_color)
sphere_shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.02)
sphere_shader.CreateInput("enable_opacity", Sdf.ValueTypeNames.Bool).Set(True)
sphere_shader.CreateInput("opacity_constant", Sdf.ValueTypeNames.Float).Set(1.0)
omni.kit.commands.execute(
    "BindMaterialCommand",
    prim_path=proto.GetPath(),
    material_path=sphere_mat,
    strength=None,
)
physicsUtils.add_physics_material_to_prim(stage, particle_system, material_path)
physicsUtils.add_physics_material_to_prim(stage, stage.GetPrimAtPath(set_path), material_path)
print(
    "same liquid on drop and film  "
    f"cohesion={COHESION} viscosity={VISCOSITY} surface_tension={SURFACE_TENSION}"
)

cam = UsdGeom.Camera.Define(stage, "/World/SplashCam")
cam.CreateClippingRangeAttr().Set(Gf.Vec2f(0.01, 100.0))
shot = VIEWS.get(VIEW)
if shot is None:
    print(f"unknown VIEW {VIEW!r}, using side")
    shot = VIEWS["side"]
focal, eye, target, up = shot
cam.CreateFocalLengthAttr().Set(focal)
view = Gf.Matrix4d()
view.SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(*up))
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
if os.environ.get("DROPLET_HEADLESS") != "1":
    timeline.play()
print("milkcrown scene ready")
