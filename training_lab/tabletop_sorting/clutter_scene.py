"""RGB-D pickup bench and batched PhysX referee for independently moving objects."""
import math
import numpy as np
import omni.usd
import omni.physics.tensors as tensors
from isaacsim.core.api import World
from isaacsim.core.utils.viewports import set_camera_view
from pxr import Gf, PhysxSchema, UsdGeom as G, UsdPhysics as P, Vt

from clutter_stock import STOCK, instance_pool, spec, variant
from cup_scene import BENCH, DT
from panda_ik import ik, joint_names, qhome
from sort_scene import Rig, SortingScene, ellipsoid
from sort_vision import PALETTE
from vision import Overhead


def mesh(stage,path,points,faces,concave=False):
    shape=G.Mesh.Define(stage,path)
    shape.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(points,np.float32)))
    shape.CreateFaceVertexCountsAttr([len(face) for face in faces])
    shape.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
    shape.CreateSubdivisionSchemeAttr("none")
    P.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr("convexDecomposition" if concave else "convexHull")
    return shape


def solid(stage,path,family,size):
    w,d,h=size
    if family in ("ball","egg","olive"):
        return ellipsoid(stage,path,size,family=="egg")
    if family in ("barrel","bottle_cap","bobbin"):
        rings={"barrel":[(-.5,.78),(-.3,.94),(0.,1.),(.3,.94),(.5,.78)],
               "bottle_cap":[(-.5,1.),(.4,.87),(.5,.80)],
               "bobbin":[(-.5,1.),(-.32,1.),(-.31,.73),(.31,.73),(.32,1.),(.5,1.)]}[family]
        pts=[(.5*w*r*math.cos(a),.5*d*r*math.sin(a),h*z) for z,r in rings
             for a in np.arange(32)*2*np.pi/32]
        faces=[list(reversed(range(32))),list(range(len(pts)-32,len(pts)))]
        for layer in range(len(rings)-1):
            for i in range(32):
                j=(i+1)%32
                faces.append([32*layer+i,32*layer+j,32*(layer+1)+j,32*(layer+1)+i])
        return mesh(stage,path,pts,faces,family=="bobbin")
    outlines={
        "carton":[(-1,-1),(1,-1),(1,1),(-1,1)],"triangle":[(-1,-1),(1,-1),(0,1)],
        "trapezoid":[(-1,-1),(1,-1),(.65,1),(-.65,1)],"kite":[(0,-1),(1,.2),(0,1),(-1,.2)],
        "cross":[(-.44,-1),(.44,-1),(.44,-.42),(1,-.42),(1,.42),(.44,.42),(.44,1),(-.44,1),(-.44,.42),(-1,.42),(-1,-.42),(-.44,-.42)],
        "elbow":[(-1,-1),(1,-1),(1,-.13),(-.13,-.13),(-.13,1),(-1,1)],
        "tee":[(-.40,-1),(.40,-1),(.40,.1),(1,.1),(1,1),(-1,1),(-1,.1),(-.40,.1)]}
    if family=="stadium":
        outline=[(side*(1-d/w)+(d/w)*np.cos(a),np.sin(a)) for side,offset in [(1,0),(-1,np.pi)]
                 for a in np.linspace(-np.pi/2,np.pi/2,17)+offset]
    elif family in outlines:
        outline=outlines[family]
    elif family in ("hexagon", "pentagon", "puck", "oval_puck"):
        sides={"hexagon":6,"pentagon":5,"puck":40,"oval_puck":40}[family]
        outline=[(np.cos(a),np.sin(a)) for a in np.arange(sides)*2*np.pi/sides]
    else:
        from conveyor_general_stock import profile_outline
        outline = profile_outline(family, w, d)
        if outline is None:
            raise ValueError(f"Unknown part geometry: {family}")
    # Each polygon is star-shaped about this interior point, including the L and T.
    center={"elbow":(-.58,-.56),"tee":(0,.43)}.get(family,(0.,0.))
    pts=[(x*w/2,y*d/2,z*h/2) for z in (-1,1) for x,y in outline]
    count=len(outline)
    pts += [(center[0]*w/2,center[1]*d/2,z*h/2) for z in (-1,1)]
    faces=[]
    for i in range(count):
        j=(i+1)%count
        faces.extend([[i,j,count+j,count+i],[2*count,j,i],[2*count+1,count+i,count+j]])
    return mesh(stage,path,pts,faces,family in ("elbow","tee","cross"))


class ClutterScene(SortingScene):
    def objects(self,names):
        self.visuals={}
        for i,name in enumerate(names):
            _,w,d,h=spec(name)
            path="/World/Items/"+name
            item=G.Xform.Define(self.stage,path)
            item.AddTranslateOp().Set(Gf.Vec3d(1.14+.058*(i%12),.64+.058*(i//12),BENCH+h/2000+.001))
            prim=item.GetPrim()
            P.RigidBodyAPI.Apply(prim)
            P.MassAPI.Apply(prim).CreateMassAttr(.020)
            body=PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            body.CreateLinearDampingAttr(.65)
            body.CreateAngularDampingAttr(2.5)
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
            family=variant(name).rsplit("_",1)[0]
            geom=solid(self.stage,path+"/Body",family,np.array([w,d,h])/1000)
            self.collide(geom.GetPrim())
            self.visuals[name]=geom


class DenseRig(Rig):
    def __init__(self,app,gui,capacity=len(STOCK), *, extra_parts=()):
        self.app,self.gui,self.preview=app,gui,None
        self.world=World(stage_units_in_meters=1.,physics_dt=DT,rendering_dt=1/30,backend="numpy",device="cpu")
        ctx=omni.usd.get_context()
        self.scene=ClutterScene(ctx.get_stage())
        self.scene.table()
        roster=instance_pool(capacity) + list(extra_parts)
        self.scene.objects(roster)
        base,fingers=self.scene.robot()
        if gui:
            set_camera_view([.98,-.84,.90],[.46,.0,.14])
        self.world.reset()
        self.sim=tensors.create_simulation_view("numpy",backend="physx",stage_id=ctx.get_stage_id())
        self.sim.set_subspace_roots("/")
        self.arm=self.sim.create_articulation_view(base)
        self.dofs=[list(self.arm.shared_metatype.dof_names).index(n) for n in joint_names]
        self.bodies=self.sim.create_rigid_body_view("/World/Items/*")
        self.contacts=self.sim.create_rigid_contact_view("/World/Items/*",fingers)
        paths=list(self.bodies.prim_paths)
        self.names=[p.split("/")[-1] for p in paths]
        if set(self.names)!=set(roster) or self.contacts.filter_count!=2:
            raise ValueError("Incomplete stock or finger sensors")
        contact_paths=list(self.contacts.sensor_paths)
        self.contact_order=[contact_paths.index(p) for p in paths]
        self.idx=np.array([0],np.uint32)
        self.indices=np.arange(len(paths),dtype=np.uint32)
        self.park=np.array([.33,.025,.34])
        self.cam=Overhead(ctx.get_stage(),self.world)
        self.cam.sensor.attach_annotators("distance_to_image_plane")

    def image(self):
        rgb=self.cam.capture()
        depth,_=self.cam.sensor.get_data("distance_to_image_plane")
        if depth is None:
            raise RuntimeError("Missing synchronized camera depth")
        return rgb,np.array(depth.numpy(),copy=True).squeeze()

    def reset(self,items):
        self.tick,self.trace=0,None
        self.q=qhome.copy()
        for _ in range(12):
            self.q=ik(self.q,self.park,0.,.100)
        self.q[7:]=.04
        self.target,self.jaw=self.park.copy(),.04
        self.cmd=self.arm.get_dof_positions().copy()
        self.cmd[0,self.dofs]=self.q
        self.arm.set_dof_positions(self.cmd,self.idx)
        self.arm.set_dof_velocities(np.zeros_like(self.cmd),self.idx)
        self.arm.set_dof_position_targets(self.cmd,self.idx)
        poses=self.bodies.get_transforms().copy()
        masses=self.bodies.get_masses().copy()
        for i,n in enumerate(self.names):
            row=items.get(n)
            if row:
                a=math.radians(row["yaw"])/2
                poses[i]=[*row["xy"],row["z"],0,0,math.sin(a),math.cos(a)]
                masses[i]=row["mass_g"]/1000
                self.scene.visuals[n].CreateDisplayColorAttr([PALETTE[row["color"]]])
            else:
                poses[i]=[1.14+.058*(i%12),.64+.058*(i//12),BENCH+spec(n)[3]/2000+.001,0,0,0,1]
        self.bodies.set_transforms(poses,self.indices)
        self.bodies.set_masses(masses,self.indices)
        self.bodies.set_velocities(np.zeros((len(poses),6),np.float32),self.indices)
        self.move(.8,self.park,.04)

    def read_motion(self,_=None):
        pos=self.bodies.get_transforms()[:,:3]
        vel=self.bodies.get_velocities()[:,:3]
        force=self.contacts.get_normal_contact_force_matrix(DT).reshape(-1,2,3)
        force=np.linalg.norm(force,axis=2)[self.contact_order]
        frame=np.column_stack([np.full(len(pos),self.tick),pos,vel,force])
        if not np.isfinite(frame).all():
            raise ValueError("Nonfinite PhysX frame")
        return frame
