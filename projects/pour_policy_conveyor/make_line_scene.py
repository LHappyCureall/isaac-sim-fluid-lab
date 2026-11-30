"""Export a replay of the first preselected held-out lot for the Isaac Sim timeline."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
from usd_support import bootstrap


def export(run, dest):
    # No Kit session, liquid re-simulation or access to an open user's stage.
    sys.path.insert(0, str(ROOT))
    from lab_paths import require_isaac_sim_root
    sdk = require_isaac_sim_root()
    handles = bootstrap(sdk)
    from pxr import Gf, Sdf, Usd, UsdGeom as U, UsdLux, UsdShade, Vt
    usd = next((sdk/"extscache").glob("omni.kit.pip_archive-*/pip_prebundle"))
    sys.path.insert(0,str(usd))
    sys.path.insert(0,str(sdk/"exts/omni.pip.compute/pip_prebundle"))
    sys.path.insert(0,str(ROOT/"assets/robot_testtube_pour/scripts"))
    import numpy as np
    import mouth_pivot_lift_geometry as geo
    from line_motion import Carrier
    import json
    protocol = json.loads((run/"protocol.json").read_text(encoding="utf8"))
    from continuous_carrier import ContinuousCarrier
    g = geo.load_geometry(geo.DEFAULT_CACHE_FILE,geo.DEFAULT_CACHE_SHA256)
    belt = (ContinuousCarrier if protocol.get("mode") == "constant_speed" else Carrier)(g.BEAKER_CENTER)
    data = np.load(run/"first_test_view.npz", allow_pickle=False)
    frames, xyz, bodies, joints = (data[k] for k in ("frames","particles","bodies","joints"))
    expected = int(protocol.get("particle_count", 2880))
    if len(xyz)!=len(frames) or xyz.shape[1:]!=(expected,3) or not np.isfinite(xyz).all():
        raise ValueError("Incomplete measured particle animation")
    if dest.exists():
        raise FileExistsError(dest)
    s = Usd.Stage.CreateNew(str(dest))
    U.SetStageMetersPerUnit(s,1.)
    U.SetStageUpAxis(s,U.Tokens.z)
    world=U.Xform.Define(s,"/World")
    s.SetDefaultPrim(world.GetPrim())
    s.SetTimeCodesPerSecond(60)
    s.SetFramesPerSecond(60)
    s.SetStartTimeCode(int(frames[0]))
    s.SetEndTimeCode(int(frames[-1]))

    def material(name,color,metal=0.,opacity=1.,rough=.4):
        mat=UsdShade.Material.Define(s,"/World/Materials/"+name)
        surf=UsdShade.Shader.Define(s,str(mat.GetPath())+"/Shader")
        surf.CreateIdAttr("UsdPreviewSurface")
        for key,typ,val in [("diffuseColor",Sdf.ValueTypeNames.Color3f,color),
                            ("metallic",Sdf.ValueTypeNames.Float,metal),
                            ("roughness",Sdf.ValueTypeNames.Float,rough),
                            ("opacity",Sdf.ValueTypeNames.Float,opacity)]:
            surf.CreateInput(key,typ).Set(val)
        mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(),"surface")
        return mat

    def finish(shape,mat):
        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(mat)
        return shape

    steel=material("BrushSteel",(.25,.29,.32),.72)
    rubber=material("Belt",(.055,.095,.105),.03)
    teal=material("Water",(.015,.43,.71),.16,1.,.15)
    glass=material("ReceiverGlass",(.62,.86,.91),.05,.14,.12)
    rim=material("Rim",(.32,.61,.68),.25,1.,.2)
    copper=material("IndexMarks",(.87,.51,.16),.1)
    def cube(name, center, dimensions, mat):
        shape=finish(U.Cube.Define(s,name),mat)
        shape.CreateSizeAttr(1.)
        op=shape.AddTranslateOp()
        op.Set(Gf.Vec3d(*center))
        shape.AddScaleOp().Set(Gf.Vec3f(*dimensions))
        return op

    def mesh(path,vertices,triangles,mat):
        obj=finish(U.Mesh.Define(s,path),mat)
        tri=np.array(triangles,dtype=np.int32).reshape(-1)
        obj.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(vertices,dtype=np.float32)))
        obj.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(tri))
        obj.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(tri)//3,3,np.int32)))
        obj.CreateSubdivisionSchemeAttr("none")
        obj.CreateDoubleSidedAttr(True)
        return obj

    x,y,z=belt.station
    y_min=float(np.min(bodies[:,1:,1]))-.13
    y_max=float(np.max(bodies[:,1:,1]))+.13
    mid=(y_min+y_max)/2
    cube("/World/Conveyor/Tread",(x,mid,-.025),(.195,y_max-y_min,.05),rubber)
    for side in (-1,1):
        cube("/World/Conveyor/Rail"+("L" if side<0 else "R"),
             (x+side*.11,mid,-.043),(.016,y_max-y_min,.085),steel)
        for i,cy in enumerate((y_min+.13,y_max-.13)):
            cube("/World/Conveyor/Leg"+str(i)+("L" if side<0 else "R"),
                 (x+side*.093,cy,-.194),(.027,.035,.31),steel)
    cube("/World/Floor",(0.,0.,-.37),(3.5,3.5,.035),steel)
    for i,cy in enumerate((y_min,y_max)):
        roller=finish(U.Cylinder.Define(s,"/World/Conveyor/Roller"+str(i)),steel)
        roller.CreateAxisAttr("X")
        roller.CreateHeightAttr(.201)
        roller.CreateRadiusAttr(.025)
        roller.AddTranslateOp().Set(Gf.Vec3d(x,cy,-.025))
    marks=[]
    for i in range(int((y_max-y_min)/belt.pitch)+1):
        marks.append(cube("/World/Conveyor/Mark"+str(i),(x,y_min,-.0002),(.177,.003,.001),copper))

    def outline(path,r,h,mat,vertical=False):
        c=finish(U.BasisCurves.Define(s,path),mat)
        c.CreateTypeAttr("linear")
        a=np.linspace(0,2*np.pi,65)
        pts=np.stack([r*np.cos(a),r*np.sin(a),np.full_like(a,h)],axis=1)
        c.CreateCurveVertexCountsAttr([len(pts)])
        c.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(pts,np.float32)))
        c.CreateWidthsAttr([.0017])
        c.SetWidthsInterpolation("constant")
    cups=[]
    v,tri=g.closed_beaker_mesh()
    labels=tuple(protocol.get("cup_labels", ("A1","B1","A2","B2")))
    if len(labels) != bodies.shape[1]-1:
        raise ValueError("Cup labels do not match the measured carriers")
    for i,label in enumerate(labels):
        path="/World/Receivers/"+label
        cups.append(U.Xform.Define(s,path).AddTranslateOp())
        mesh(path+"/Glass",np.asarray(v)-belt.station,tri,glass)
        outline(path+"/Lip",g.BEAKER_RADIUS,g.BEAKER_HEIGHT,rim)
        outline(path+"/Base",g.BEAKER_RADIUS,0.,rim)
    if "refill_mouth" in protocol:
        mouth=np.asarray(protocol["refill_mouth"],dtype=float)
        tank=finish(U.Cylinder.Define(s,"/World/Refill/Tank"),glass)
        tank.CreateAxisAttr("Z")
        tank.CreateRadiusAttr(.016)
        tank.CreateHeightAttr(.09)
        tank.AddTranslateOp().Set(Gf.Vec3d(float(mouth[0]), float(mouth[1]), float(mouth[2])+.07))
        nozzle=finish(U.Cylinder.Define(s,"/World/Refill/Nozzle"),rim)
        nozzle.CreateAxisAttr("Z")
        nozzle.CreateRadiusAttr(.004)
        nozzle.CreateHeightAttr(.02)
        nozzle.AddTranslateOp().Set(Gf.Vec3d(float(mouth[0]), float(mouth[1]), float(mouth[2])+.012))

    tube=U.Xform.Define(s,"/World/Tube")
    tube_op=tube.AddTransformOp()
    v,tri=g.rounded_testtube_mesh()
    mesh("/World/Tube/Glass",v,tri,glass)
    outline("/World/Tube/Mouth",g.TUBE_RADIUS,g.TUBE_LENGTH,rim)
    water=U.PointInstancer.Define(s,"/World/MeasuredWater")
    bead=finish(U.Sphere.Define(s,str(water.GetPath())+"/Bead"),teal)
    bead.CreateRadiusAttr(.0017)
    water.CreatePrototypesRel().SetTargets([bead.GetPath()])
    water.CreateProtoIndicesAttr(Vt.IntArray.FromNumpy(np.zeros(xyz.shape[1],np.int32)))
    points=water.CreatePositionsAttr()

    asset=ROOT/"assets/robot_testtube_pour/franka/panda_arm_hand/panda_arm_hand.usda"
    robot=U.Xform.Define(s,"/World/Franka")
    robot.GetPrim().GetReferences().AddReference(os.path.relpath(asset,dest.parent).replace(os.sep,"/"))
    s.GetPrimAtPath("/World/Franka/Physics").SetActive(False)
    links={}
    for prim in Usd.PrimRange(robot.GetPrim()):
        schemas=prim.GetAppliedSchemas()
        retained=[name for name in schemas if not name.lower().startswith(("physics","physx","newton","isaac"))]
        if schemas!=retained:
            prim.SetMetadata("apiSchemas",Sdf.TokenListOp.CreateExplicit(retained))
        if prim.GetName().startswith("panda_") and prim.IsA(U.Xform):
            links[prim.GetName()]=U.Xformable(prim)
    def transform_op(obj):
        obj.ClearXformOpOrder()
        return obj.AddTransformOp(opSuffix="measured")
    def mat4(m):
        return Gf.Matrix4d(*np.asarray(m).T.ravel().tolist())
    transform_op(robot).Set(mat4(g._CACHE["base_world_matrix_col"]))
    transform_op(links["panda_link0"]).Set(Gf.Matrix4d(1.))
    link_ops=[transform_op(links["panda_link"+str(i)]) for i in range(1,8)]
    transform_op(links["panda_link8"]).Set(Gf.Matrix4d(1.))
    transform_op(links["panda_hand"]).Set(mat4(g._CACHE["hand_fixed_matrix_col"]))
    for label,sign in (("panda_leftfinger",1),("panda_rightfinger",-1)):
        finger=links[label]
        m=finger.GetLocalTransformation()
        p=m.ExtractTranslation()
        m.SetTranslateOnly(Gf.Vec3d(p[0],p[1]+sign*(g.TUBE_RADIUS+g.TUBE_THICKNESS),p[2]))
        transform_op(finger).Set(m)

    for i,frame in enumerate(frames):
        key=int(frame)
        t=key/60
        points.Set(Vt.Vec3fArray.FromNumpy(xyz[i].astype(np.float32,copy=False)),key)
        for op,c in zip(cups,bodies[i,1:,:3]):
            op.Set(Gf.Vec3d(*c.astype(float)),key)
        for j,angle in enumerate(joints[i]):
            a,b=np.cos(angle),np.sin(angle)
            rz=np.array(((a,-b,0,0),(b,a,0,0),(0,0,1,0),(0,0,0,1)))
            link_ops[j].Set(mat4(g._CACHE["origin_matrices_col"][j] @ rz),key)
        tube_op.Set(mat4(g._hand_matrix(joints[i]) @ g._HAND_TO_TUBE),key)
        for j,op in enumerate(marks):
            cy=y_min + ((j*belt.pitch + belt.location(t)[0]) % (y_max-y_min))
            op.Set(Gf.Vec3d(x,cy,-.0002),key)
    dome=UsdLux.DomeLight.Define(s,"/World/Studio")
    dome.CreateIntensityAttr(650.)
    sun=UsdLux.DistantLight.Define(s,"/World/Key")
    sun.CreateIntensityAttr(1300.)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(-28,22,-15))
    camera=U.Camera.Define(s,"/World/LineCamera")
    camera.CreateFocalLengthAttr(31.)
    eye=Gf.Vec3d(1.47,-1.52,.97)
    target=Gf.Vec3d(.28,.07,.16)
    camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye,target,Gf.Vec3d(0,0,1)).GetInverse())
    s.GetRootLayer().customLayerData={"cameraSettings":{"boundCamera":str(camera.GetPath())},
           "measurement":protocol.get("measurement",
               "One held-out lot, measured liquid particles sampled at 10 Hz.")}
    s.GetRootLayer().Save()
    check=Usd.Stage.Open(str(dest))
    inst=U.PointInstancer(check.GetPrimAtPath("/World/MeasuredWater"))
    if len(inst.GetPositionsAttr().GetTimeSamples())!=len(frames):
        raise ValueError("USD sample verification")
    for i in (0,len(frames)//2,len(frames)-1):
        frame=int(frames[i])
        cache=U.XformCache(frame)
        hand=check.GetPrimAtPath(links["panda_hand"].GetPrim().GetPath())
        hand_m=np.array(cache.GetLocalToWorldTransform(hand)).T
        if not np.allclose(hand_m, g._hand_matrix(joints[i]), atol=1.e-5):
            raise ValueError("Rendered robot does not match measured FK")
        for op,c in zip(cups,bodies[i,1:,:3]):
            prim=check.GetPrimAtPath(op.GetAttr().GetPrimPath())
            if not np.allclose(np.array(cache.GetLocalToWorldTransform(prim).ExtractTranslation()),c):
                raise ValueError("Rendered carrier position differs from simulation")
    print(f"Verified {len(frames)} water samples, {len(labels)} cup tracks and Franka FK in {dest}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    export(args.run.resolve(),args.run.resolve()/"conveyor_10ml.usdc")
