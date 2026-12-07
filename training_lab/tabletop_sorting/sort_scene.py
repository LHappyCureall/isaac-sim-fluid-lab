"""Procedural tabletop objects, two walled bins, and a contact-driven Franka."""
import math
import numpy as np
import omni.usd
import omni.physics.tensors as tensors
from isaacsim.core.api import World
from isaacsim.core.utils.viewports import set_camera_view
from pxr import Gf, PhysxSchema, UsdGeom as G, UsdPhysics as P, Vt
from cup_scene import BENCH, DT, CellScene
from panda_ik import ik, qhome, joint_names, vel
from vision import Overhead
from sort_vision import CATALOG, BINS, PALETTE

RIM=BENCH+.061


def ellipsoid(stage,path,size,apple):
    a,b,c=np.asarray(size)/2
    pts=[]; indices=[]; counts=[]
    for j in range(17):
        lat=np.pi*(j/16-.5)
        for i in range(32):
            lon=2*np.pi*i/32
            r=np.cos(lat)*(1+.046*np.sin(lat) if apple else 1)
            pts.append((a*r*np.cos(lon),b*r*np.sin(lon),c*np.sin(lat)))
    for j in range(16):
        for i in range(32):
            ix=j*32+i; k=j*32+(i+1)%32
            indices.extend((ix,k,k+32,ix+32)); counts.append(4)
    mesh=G.Mesh.Define(stage,path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(pts,np.float32)))
    mesh.CreateFaceVertexIndicesAttr(indices); mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateSubdivisionSchemeAttr("none")
    P.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    return mesh


class SortingScene(CellScene):
    def objects(self):
        self.visuals={}
        for i,(name,(kind,w,d,h,_)) in enumerate(CATALOG.items()):
            path="/World/Items/"+name
            obj=G.Xform.Define(self.stage,path)
            obj.AddTranslateOp().Set(Gf.Vec3d(1.2+i*.07,.7,BENCH+h/2000+.001))
            P.RigidBodyAPI.Apply(obj.GetPrim())
            P.MassAPI.Apply(obj.GetPrim()).CreateMassAttr(CATALOG[name][4]/1000)
            rb=PhysxSchema.PhysxRigidBodyAPI.Apply(obj.GetPrim())
            rb.CreateLinearDampingAttr(.65); rb.CreateAngularDampingAttr(2.5)
            PhysxSchema.PhysxContactReportAPI.Apply(obj.GetPrim()).CreateThresholdAttr(0.)
            size=np.array([w,d,h])/1000
            if kind=="round":
                geom=ellipsoid(self.stage,path+"/Body",size,name=="apple")
                self.collide(geom.GetPrim())
            else:
                geom=self.box(path+"/Body",(0,0,0),size,(.8,.22,.04))
            visuals=[geom]
            if name.startswith("brick"):
                nx,ny={"brick_2x2":(2,2),"brick_2x3":(3,2),"brick_1x2":(2,1)}[name]
                for k in range(nx*ny):
                    s=G.Cylinder.Define(self.stage,path+"/Stud"+str(k))
                    s.CreateRadiusAttr(.004); s.CreateHeightAttr(.003)
                    s.AddTranslateOp().Set(Gf.Vec3d((k%nx-(nx-1)/2)*.014,(k//nx-(ny-1)/2)*.014,h/2000+.0015))
                    visuals.append(s)
            self.visuals[name]=visuals

    def table(self):
        self.furniture()
        self.stage.RemovePrim("/World/Tray")
        G.Cube.Get(self.stage,"/World/Bench").CreateDisplayColorAttr([(.31,.31,.31)])
        self.box("/World/Storage",(1.6,.7,.075),(1.2,.25,.05),(.35,.35,.35))
        for kind,(cx,cy) in BINS.items():
            color=(.24,.44,.48) if kind=="round" else (.59,.45,.29)
            if kind=="round":
                disk=G.Cylinder.Define(self.stage,"/World/RoundBase")
                disk.CreateRadiusAttr(.097); disk.CreateHeightAttr(.006)
                disk.AddTranslateOp().Set(Gf.Vec3d(cx,cy,BENCH+.003))
                disk.CreateDisplayColorAttr([color]); self.collide(disk.GetPrim())
                for i in range(28):
                    t=2*np.pi*i/28
                    self.box("/World/RoundWall"+str(i),(cx+.095*np.cos(t),cy+.095*np.sin(t),BENCH+.032),
                             (.006,.023,.058),color,(0,0,math.degrees(t)))
            else:
                self.box("/World/BoxBase",(cx,cy,BENCH+.003),(.203,.190,.006),color)
                for axis in (0,1):
                    for side in (-1,1):
                        pos=[cx,cy,BENCH+.032]; pos[axis]+=side*(.100 if axis==0 else .092)
                        dims=[.205,.190,.058]; dims[axis]=.006
                        self.box(f"/World/BoxWall{axis}_{side+1}",pos,dims,color)


class Rig:
    def __init__(self,app,gui):
        self.app,self.gui=app,gui
        self.preview=None
        self.world=World(stage_units_in_meters=1.,physics_dt=DT,rendering_dt=1/30,backend="numpy",device="cpu")
        ctx=omni.usd.get_context()
        scene=SortingScene(ctx.get_stage()); self.scene=scene
        scene.table(); scene.objects()
        base,fingers=scene.robot()
        if gui: set_camera_view([1.03,-.85,.80],[.46,.02,.15])
        self.world.reset()
        self.sim=tensors.create_simulation_view("numpy",backend="physx",stage_id=ctx.get_stage_id())
        self.sim.set_subspace_roots("/")
        self.arm=self.sim.create_articulation_view(base)
        self.dofs=[list(self.arm.shared_metatype.dof_names).index(n) for n in joint_names]
        self.bodies={n:self.sim.create_rigid_body_view("/World/Items/"+n) for n in CATALOG}
        self.contacts={n:self.sim.create_rigid_contact_view("/World/Items/"+n,fingers) for n in CATALOG}
        self.idx=np.array([0],np.uint32)
        self.cam=Overhead(ctx.get_stage(),self.world)
        self.park=np.array([.33,.025,.34])

    def make_preview(self):
        from isaacsim.sensors.experimental.rtx import CameraSensor
        stage=omni.usd.get_context().get_stage()
        cam=G.Camera.Define(stage,"/World/SortOverview")
        cam.CreateFocalLengthAttr(26.)
        mat=Gf.Matrix4d().SetLookAt(Gf.Vec3d(.88,-.82,.82),Gf.Vec3d(.44,.003,.17),Gf.Vec3d(0,0,1))
        cam.MakeMatrixXform().Set(mat.GetInverse())
        self.preview=CameraSensor(str(cam.GetPath()),resolution=(540,960),annotators=["rgb"])
        for _ in range(12): self.world.render()

    def save_preview(self,path):
        import omni.replicator.core as rep
        from PIL import Image
        self.world.render()
        rep.orchestrator.step(rt_subframes=8,delta_time=0.,pause_timeline=False,wait_for_render=True)
        data,_=self.preview.get_data("rgb")
        Image.fromarray(np.asarray(data.numpy()[...,:3],np.uint8)).save(path)

    def reset(self,items):
        self.tick=0; self.trace=None
        self.q=qhome.copy()
        for _ in range(12): self.q=ik(self.q,self.park,0.,.100)
        self.q[7:]=.04; self.target=self.park.copy(); self.jaw=.04
        self.cmd=self.arm.get_dof_positions().copy(); self.cmd[0,self.dofs]=self.q
        self.arm.set_dof_positions(self.cmd,self.idx)
        self.arm.set_dof_velocities(np.zeros_like(self.cmd),self.idx)
        self.arm.set_dof_position_targets(self.cmd,self.idx)
        chosen={item["name"]:item for item in items}
        for i,(n,body) in enumerate(self.bodies.items()):
            s=chosen.get(n)
            xy=s["xy"] if s else (1.2+.07*i,.7)
            a=math.radians(s["yaw"])/2 if s else 0.
            pose=[*xy,BENCH+CATALOG[n][3]/2000+.0008,0,0,np.sin(a),np.cos(a)]
            body.set_transforms(np.array([pose],np.float32),self.idx)
            body.set_velocities(np.zeros((1,6),np.float32),self.idx)
            if s:
                body.set_masses(np.array([s["mass_g"]/1000],np.float32),self.idx)
                for geom in self.scene.visuals[n]: geom.CreateDisplayColorAttr([PALETTE[s["color"]]])
        self.move(.45,self.park,.04)

    def pos(self,n):
        return self.bodies[n].get_transforms()[0,:3].astype(float)

    def read_motion(self,n):
        pos=self.pos(n); v=self.bodies[n].get_velocities()[0,:3].astype(float)
        forces=np.linalg.norm(self.contacts[n].get_normal_contact_force_matrix(DT).reshape(2,3),axis=1)
        row=[self.tick,*pos,*v,*forces]
        if not np.isfinite(row).all(): raise ValueError("Nonfinite body or finger readings")
        return list(map(float,row))

    def step(self,target,jaw):
        if not self.app.is_running(): raise InterruptedError("Isaac Sim was closed")
        if self.tick%2==0:
            ref=ik(self.q,target,getattr(self,"wrist_yaw",0.),.100); ref[7:]=jaw
            self.q+=np.clip(ref-self.q,-vel*2*DT*.88,vel*2*DT*.88)
            self.cmd[0,self.dofs]=self.q
            self.arm.set_dof_position_targets(self.cmd,self.idx)
        self.world.step(render=False); self.tick+=1
        if self.gui and self.tick%4==0: self.world.render()
        if self.trace is not None: self.trace.append(self.read_motion(self.watch))

    def move(self,seconds,target,jaw):
        end=np.array(target,float); count=max(1,round(seconds/DT))
        for i in range(1,count+1):
            t=i/count; u=t*t*(3-2*t)
            self.step(self.target+(end-self.target)*u,self.jaw+(jaw-self.jaw)*u)
        self.target=end; self.jaw=jaw

    def approach_pick(self, xy, z=.265):
        self.move(.72,[*xy,z],.04)

    def return_after_throw(self, x, y):
        self.move(.32,[x,y,.345],.04)
        self.move(.65,self.park,.04)

    def toss(self,name,xy,kind,release_y,lane,delay,preview_path, *, pick_z=None,pick_yaw=0.,
             park_observation_s=.55, close_s=.34, throw_height_m=.295,
             descend_s=.55, lift_s=.47, prethrow_s=.72, throw_speed_m_s=.66,
             approach_z_m=.265, lift_z_m=.257, post_open_ticks=None):
        # Only the referee uses 'name' to read body/contact evidence.
        cx,cy=BINS[kind]; x=cx+lane
        self.watch=name; self.trace=[]
        z=BENCH+.019 if pick_z is None else pick_z
        self.wrist_yaw=pick_yaw
        approach_start = self.tick
        self.approach_pick(xy, approach_z_m)
        self.approach_ticks = self.tick-approach_start
        self.move(descend_s,[*xy,z],.04)
        self.move(close_s,[*xy,z],.007)
        self.move(lift_s,[*xy,lift_z_m],.007)
        self.wrist_yaw=0.
        self.move(prethrow_s,[x,-.063,throw_height_m],.007)
        start=len(self.trace)
        speed=throw_speed_m_s; y=-.063; h=throw_height_m; opened=False
        for i in range(48):
            v=speed*min(1.,(i+1)/10)
            y+=v*DT
            if y>=release_y and not opened:
                opened=True; open_i=i; open_index=len(self.trace)
            jaw=min(.04,.007+.011*max(0,i-open_i-delay+1)) if opened else .007
            self.step([x,y,h],jaw)
            if preview_path is not None and opened and i==open_i+delay+15:
                self.save_preview(preview_path)
            if preview_path is None and post_open_ticks is not None and opened and i>=open_i+delay+post_open_ticks:
                break
        if not opened: raise RuntimeError("Scheduled release outside swing")
        self.target=np.array([x,y,h]); self.jaw=jaw
        return_start = self.tick
        self.return_trace_start = len(self.trace)
        self.return_after_throw(x,y)
        self.return_ticks = self.tick-return_start
        self.move(park_observation_s,self.target,.04)
        trace=np.asarray(self.trace); self.trace=None
        return trace,start,open_index,open_index+delay
