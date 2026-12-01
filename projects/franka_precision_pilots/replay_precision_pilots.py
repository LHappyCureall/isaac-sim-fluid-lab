"""Author a view-only OpenUSD replay from recorded PhysX transforms."""
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade
import numpy as np

def save_replay(source, out, samples, link_names, dt):
    stage=Usd.Stage.CreateNew(str(out/"replay.usdc"))
    world=UsdGeom.Xform.Define(stage,"/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage,"Z")
    UsdGeom.SetStageMetersPerUnit(stage,1.)
    stage.SetTimeCodesPerSecond(1/dt)
    stage.SetFramesPerSecond(24.)
    stage.SetStartTimeCode(samples[0][0])
    stage.SetEndTimeCode(samples[-1][0])
    colors={"arm":(.76,.80,.82),"finger":(.12,.16,.18),"bench":(.14,.22,.25),
            "sample":(.02,.50,.68),"rack":(.90,.49,.12),"panel":(.22,.49,.43)}
    mats={}
    for name,color in colors.items():
        material=UsdShade.Material.Define(stage,"/World/Looks/"+name)
        shader=UsdShade.Shader.Define(stage,str(material.GetPath())+"/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor",Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness",Sdf.ValueTypeNames.Float).Set(.38)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),"surface")
        mats[name]=material
    def bind(geom,key):
        UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(mats[key])
    def pose_ops(xf):
        return xf.AddTranslateOp(),xf.AddOrientOp()
    def set_pose(ops,pose,frame):
        p,q=pose[:3],pose[3:]
        ops[0].Set(Gf.Vec3d(*[float(v) for v in p]),frame)
        ops[1].Set(Gf.Quatf(float(q[3]),Gf.Vec3f(*[float(v) for v in q[:3]])),frame)
    ops=[]
    for name in link_names:
        orig=source.GetPrimAtPath("/World/Panda/"+name)
        rb=UsdGeom.Xform.Define(stage,"/World/Panda/"+name)
        ops.append(pose_ops(rb))
        for child in orig.GetChildren():
            path=str(rb.GetPath())+"/"+child.GetName()
            if child.IsA(UsdGeom.Mesh):
                src=UsdGeom.Mesh(child)
                dst=UsdGeom.Mesh.Define(stage,path)
                dst.CreatePointsAttr(src.GetPointsAttr().Get())
                dst.CreateFaceVertexCountsAttr(src.GetFaceVertexCountsAttr().Get())
                dst.CreateFaceVertexIndicesAttr(src.GetFaceVertexIndicesAttr().Get())
                dst.CreateSubdivisionSchemeAttr("none")
            elif child.IsA(UsdGeom.Sphere):
                dst=UsdGeom.Sphere.Define(stage,path)
                dst.CreateRadiusAttr(UsdGeom.Sphere(child).GetRadiusAttr().Get())
            else:continue
            dst.AddTransformOp().Set(UsdGeom.Xformable(child).GetLocalTransformation())
            bind(dst,"finger" if "finger" in name or "probe" in name or name=="panda_hand" else "arm")
    sample_ops=None
    for prim in source.Traverse():
        if not prim.IsA(UsdGeom.Cube):continue
        path=str(prim.GetPath())
        if not path.startswith(("/World/Bench","/World/Rack/","/World/Panel","/World/Sample")):continue
        cube=UsdGeom.Cube.Define(stage,path)
        cube.CreateSizeAttr(1.)
        if path=="/World/Sample":
            sample_ops=pose_ops(cube)
            cube.AddScaleOp().Set(prim.GetAttribute("xformOp:scale").Get())
        else:cube.AddTransformOp().Set(UsdGeom.Xformable(prim).GetLocalTransformation())
        bind(cube,"sample" if path.endswith("Sample") else "panel" if path.endswith("Panel") else "rack" if "/Rack/" in path else "bench")
    if source.GetPrimAtPath("/World/Panel"):
        stem=UsdGeom.Cylinder.Define(stage,"/World/Panda/panda_hand/ToolStem")
        stem.CreateRadiusAttr(.003)
        stem.CreateHeightAttr(.065)
        stem.AddTranslateOp().Set(Gf.Vec3d(0.,0.,.095))
        bind(stem,"rack")
    for t,links,obj in samples:
        for pair,pose in zip(ops,links):set_pose(pair,pose,t)
        if obj is not None:set_pose(sample_ops,obj,t)
    camera=UsdGeom.Camera.Define(stage,"/World/Overview")
    camera.CreateFocalLengthAttr(24.)
    camera.CreateClippingRangeAttr((.01,20.))
    eye=Gf.Vec3d(1.08,-.93,.67)
    aim=Gf.Vec3d(.26,0,.24)
    camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye,aim,Gf.Vec3d(0,0,1)).GetInverse())
    UsdLux.DomeLight.Define(stage,"/World/Studio").CreateIntensityAttr(540.)
    sun=UsdLux.DistantLight.Define(stage,"/World/Key")
    sun.CreateIntensityAttr(1600.)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(22,-30,-30))
    stage.GetRootLayer().customLayerData={"cameraSettings":{"boundCamera":"/World/Overview"}}
    stage.GetRootLayer().Save()
    reopened=Usd.Stage.Open(str(out/"replay.usdc"))
    assert reopened.GetPrimAtPath("/World/Overview").IsValid()
    timeline=[r[0] for r in samples]
    for i,name in enumerate(link_names):
        xf=UsdGeom.Xformable(reopened.GetPrimAtPath("/World/Panda/"+name))
        pos,rot=xf.GetOrderedXformOps()
        assert pos.GetTimeSamples()==timeline and rot.GetTimeSamples()==timeline
        for frame,links,obj in (samples[0],samples[len(samples)//2],samples[-1]):
            assert np.allclose(pos.Get(frame),links[i,:3],atol=1e-6)
