"""Export one measured air-hockey shot to a view-only Isaac Sim scene."""
import argparse
import os
import sys
from pathlib import Path
import importlib.util

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from lab_paths import require_isaac_sim_root
sdk = require_isaac_sim_root()
if importlib.util.find_spec("numpy") is None:
    bundle, = (sdk/"extscache").glob("omni.kit.pip_archive-*/pip_prebundle/numpy")
    sys.path.insert(0,str(bundle.parent))
import numpy as np
sys.path.insert(0,str(root/"projects/pour_policy_conveyor"))
from usd_support import bootstrap
dll_handles=bootstrap(sdk)
from pxr import Gf, Sdf, Usd, UsdGeom as G, UsdLux, UsdShade, UsdUtils

def export(folder, destination):
    if destination.exists():
        raise FileExistsError(destination)
    saved=np.load(folder/"poses.npz",allow_pickle=False)
    frames=saved["frames"]; poses=saved["links"]; puck=saved["puck"]
    names=list(saved["link_names"])
    assert len(frames)==len(poses)==len(puck) and len(frames)>2
    asset = Path(os.environ.get("HOCKEY_FRANKA_USD", root / "assets/robot_testtube_pour/franka/panda_arm_hand/panda_arm_hand.usda"))
    stage=Usd.Stage.CreateNew(str(destination))
    world=G.Xform.Define(stage,"/World")
    stage.SetDefaultPrim(world.GetPrim())
    G.SetStageMetersPerUnit(stage,1.); G.SetStageUpAxis(stage,"Z")
    stage.SetTimeCodesPerSecond(240); stage.SetFramesPerSecond(30.)
    stage.SetStartTimeCode(int(frames[0])); stage.SetEndTimeCode(int(frames[-1]))
    robot=G.Xform.Define(stage,"/World/Franka").GetPrim()
    robot.GetReferences().AddReference(os.path.relpath(asset,destination.parent).replace(os.sep,"/"))
    stage.GetPrimAtPath("/World/Franka/Physics").SetActive(False)
    link_paths={}
    for p in Usd.PrimRange(robot):
        keep=[a for a in p.GetAppliedSchemas() if not a.lower().startswith(("physics","physx","newton","isaac"))]
        if keep!=p.GetAppliedSchemas():
            p.SetMetadata("apiSchemas",Sdf.TokenListOp.CreateExplicit(keep))
        if p.IsA(G.Mesh) and G.Imageable(p).ComputePurpose()=="guide":
            G.Imageable(p).CreateVisibilityAttr().Set("invisible")
        if p.GetName() not in names:continue
        link_paths[p.GetName()]=p.GetPath()
        x=G.Xformable(p); x.ClearXformOpOrder()
        tr=x.AddTranslateOp(opSuffix="readback"); rot=x.AddOrientOp(opSuffix="readback")
        x.SetResetXformStack(True)
        i=names.index(p.GetName())
        for tick,pose in zip(frames,poses[:,i]):
            tr.Set(Gf.Vec3d(*pose[:3].astype(float)),int(tick))
            rot.Set(Gf.Quatf(float(pose[6]),Gf.Vec3f(*pose[3:6].astype(float))),int(tick))
    assert set(link_paths)==set(names)
    def material(name,rgb):
        m=UsdShade.Material.Define(stage,"/World/Looks/"+name)
        surf=UsdShade.Shader.Define(stage,m.GetPath().AppendChild("Preview"))
        surf.CreateIdAttr("UsdPreviewSurface")
        surf.CreateInput("diffuseColor",Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        surf.CreateInput("roughness",Sdf.ValueTypeNames.Float).Set(.48)
        m.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(),"surface")
        return m
    teal=material("Rink",(.025,.23,.27));white=material("Lines",(.78,.88,.90))
    red=material("Puck",(.85,.075,.035));blue=material("Mallet",(.06,.24,.78))
    def cube(name,center,size,mat):
        c=G.Cube.Define(stage,"/World/"+name); c.CreateSizeAttr(1)
        c.AddTranslateOp().Set(Gf.Vec3d(*center));c.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(mat)
    cube("Table",(.54,0,.0825),(.66,.45,.035),teal)
    cube("ReturnLine",(.565,0,.10008),(.002,.448,.00010),white)
    def cylinder(path,r,h,mat):
        c=G.Cylinder.Define(stage,path);c.CreateRadiusAttr(r);c.CreateHeightAttr(h)
        UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(mat)
        return c
    disk=cylinder("/World/Puck",.022,.012,red)
    tr=disk.AddTranslateOp();rot=disk.AddOrientOp()
    for tick,pose in zip(frames,puck):
        tr.Set(Gf.Vec3d(*pose[:3].astype(float)),int(tick))
        rot.Set(Gf.Quatf(float(pose[6]),Gf.Vec3f(*pose[3:6].astype(float))),int(tick))
    palm=link_paths["panda_hand"]
    cylinder(palm.AppendChild("Mallet"),.033,.018,blue).AddTranslateOp().Set(Gf.Vec3d(0,0,.155))
    cylinder(palm.AppendChild("Handle"),.010,.074,blue).AddTranslateOp().Set(Gf.Vec3d(0,0,.112))
    camera=G.Camera.Define(stage,"/World/Overview")
    camera.CreateFocalLengthAttr(33.)
    camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(1.22,-.99,.86),Gf.Vec3d(.36,0,.22),Gf.Vec3d(0,0,1)).GetInverse())
    UsdLux.DomeLight.Define(stage,"/World/Studio").CreateIntensityAttr(640.)
    sun=UsdLux.DistantLight.Define(stage,"/World/Key");sun.CreateIntensityAttr(1800.);sun.AddRotateXYZOp().Set(Gf.Vec3f(-28,22,-15))
    stage.GetRootLayer().customLayerData={"cameraSettings":{"boundCamera":"/World/Overview"}}
    stage.GetRootLayer().Save()
    check=Usd.Stage.Open(str(destination))
    assert not UsdUtils.ComputeAllDependencies(str(destination))[2]
    for idx,tick in enumerate(frames):
        cache=G.XformCache(int(tick))
        for name,expected in [(path,poses[idx,names.index(k)]) for k,path in link_paths.items()]+[("/World/Puck",puck[idx])]:
            actual=cache.GetLocalToWorldTransform(check.GetPrimAtPath(name))
            assert np.allclose(actual.ExtractTranslation(),expected[:3],atol=1e-6)
            q=actual.ExtractRotationQuat()
            assert abs(np.dot([*q.GetImaginary(),q.GetReal()],expected[3:]))>1.-1e-6
    print(f"Verified {len(frames)} measured poses for {len(link_paths)} links and the puck")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("case",type=Path);p.add_argument("destination",type=Path)
    args=p.parse_args();export(args.case.resolve(),args.destination.resolve())
