"""Live PhysX infeed, end stop and Franka at the RGB-D sorting station (metres)."""
import math
import json
from collections import deque
from hashlib import sha256

import numpy as np
import omni.usd
from isaacsim.core.utils.viewports import set_camera_view
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

from clutter_scene import DenseRig
from clutter_stock import STOCK, spec, variant
from cup_scene import CellScene, DT
from sort_vision import PALETTE

Y = -.145
TOP = .118
START_X, END_X, INLET_X = 1.07, .427, 1.005
SPEED = .145
PITCH = .060  # Minimum measured centre spacing at the inlet (m).
EYE, LOOK = (.05, -1.53, 1.06), (.47, -.015, .26)


def trim(stage, name, xyz, dims, color):
    shape = UsdGeom.Cube.Define(stage, "/World/Conveyor/" + name)
    shape.CreateSizeAttr(1)
    translate = shape.AddTranslateOp()
    translate.Set(Gf.Vec3d(*xyz))
    shape.AddScaleOp().Set(Gf.Vec3f(*dims))
    shape.CreateDisplayColorAttr([color])
    return translate


class ConveyorRig(DenseRig):
    def __init__(self, app, gui, *, extra_parts=()):
        ctx = omni.usd.get_context()
        if not ctx.get_stage():
            ctx.new_stage()
        stage = ctx.get_stage()
        self.stage_context = ctx
        self.stage_id = ctx.get_stage_id()
        bench = CellScene(stage)
        root = "/World/Conveyor/"
        length = START_X - END_X
        middle = (START_X + END_X) / 2
        belt = bench.box(root + "Belt", (middle, Y, TOP-.012), (length, .145, .024), (.09,.11,.12))
        body = UsdPhysics.RigidBodyAPI.Apply(belt.GetPrim())
        body.CreateKinematicEnabledAttr(True)
        surface = PhysxSchema.PhysxSurfaceVelocityAPI.Apply(belt.GetPrim())
        self.velocity = surface.CreateSurfaceVelocityAttr()
        self.velocity.Set(Gf.Vec3f(-SPEED, 0, 0))
        for i, side in enumerate((-1, 1)):
            # Leave the last 105 mm open so an open finger can approach from either side.
            guide_start=END_X+.105
            bench.box(root + f"Guide{i}", ((guide_start+START_X)/2,Y+side*.076,TOP-.002),
                      (START_X-guide_start,.009,.028), (.32,.35,.36))
            for j,x in enumerate((.80,1.026)):
                trim(stage,f"Support{i}_{j}", (x,Y+side*.063,TOP-.070),
                     (.026,.018,.104), (.21,.24,.26))
        bench.box(root + "EndStop", (END_X, Y, TOP+.0065), (.01,.149,.016), (.45,.46,.46))
        self.markers = [trim(stage,f"Index{i}", (middle,Y,TOP+.0002), (.003,.137,.00035),
                             (.25,.27,.28)) for i in range(8)]
        for i,x in enumerate((START_X, END_X)):
            roll = UsdGeom.Cylinder.Define(stage,root + f"Roller{i}")
            roll.CreateAxisAttr("Y")
            roll.CreateHeightAttr(.142)
            roll.CreateRadiusAttr(.012)
            roll.AddTranslateOp().Set(Gf.Vec3d(x,Y,TOP-.012))
            roll.CreateDisplayColorAttr([(.26,.28,.29)])
        # The second copy of each SKU can enter while the first remains in a bin.
        shelf = bench.box(root+"SpareStockShelf",(1.6,.975,.075),(1.2,.30,.05),(.35,.35,.35))
        UsdGeom.Imageable(shelf.GetPrim()).MakeInvisible()
        super().__init__(app, gui, capacity=2*len(STOCK), extra_parts=extra_parts)
        self.pending = deque()
        self.feed_count = 0
        self.feed_hash = sha256()
        self.driving = True
        self.belt_distance = 0.
        self.max_on_belt = 0
        self.entry_spacing = {}
        self.action_snapshot = None
        self.admissions = {}
        self.panel = self.label = None
        self.pause_requested = False
        self.ending = False
        self.return_profile = None
        UsdGeom.Imageable(stage.GetPrimAtPath("/World/Storage")).MakeInvisible()
        self.displays = [UsdGeom.Imageable(stage.GetPrimAtPath("/World/Items/"+n)) for n in self.names]
        for display in self.displays:
            display.MakeInvisible()
        if gui:
            import omni.ui as ui
            set_camera_view(EYE, LOOK)
            self.panel=ui.Window("Franka | Conveyor sorter",width=366,height=112)
            with self.panel.frame:
                with ui.VStack(spacing=4):
                    self.label=ui.Label("Starting conveyor")
                    with ui.HStack():
                        ui.Button("Pause / Resume",clicked_fn=self.toggle_pause)
                        ui.Button("Stop infeed / drain",clicked_fn=self.stop_infeed)
        self.wait_for_playback()
        self.reset({})

    def approach_pick(self, xy, z=.265):
        profile = self.return_profile
        if profile and np.allclose(self.target, profile["standby_xyz_m"]):
            self.move(profile["approach_s"], [*xy,z], .04)
        else:
            super().approach_pick(xy, z)

    def return_after_throw(self, x, y):
        profile = self.return_profile
        if not profile:
            super().return_after_throw(x, y)
            return
        # Open gripper first backs up over the bin rim, then returns beside
        # the station. Keep the centre of the overhead RGB-D view clear.
        self.move(profile.get("backup_s", .18), [x, y-.025, .330], .04)
        cross_s = profile.get("round_cross_s", profile["cross_s"]) if x < .45 else profile["cross_s"]
        self.move(cross_s, profile["standby_xyz_m"], .04)
        self._observe_next_hold = getattr(self, "early_scan", None) is not None

    def move(self, seconds, target, jaw):
        if getattr(self, "_observe_next_hold", False):
            # The toss caller now holds the returned pose and open jaw while the
            # thrown piece settles. Sample within this exact stationary segment.
            from conveyor_early_scan import PERIOD_S
            self._observe_next_hold = False
            ticks, interval = round(seconds / DT), round(PERIOD_S / DT)
            if ticks > interval and np.array_equal(self.target, target) and self.jaw == jaw:
                super().move((ticks - interval) * DT, target, jaw)
                self.early_scan.capture(self, interval)
                return super().move(interval * DT, target, jaw)
        return super().move(seconds, target, jaw)

    def toggle_pause(self):
        if self.pause_requested:
            self.pause_requested=False
            self.world.play()
        else:
            self.pause_requested=True
            self.world.pause()

    def stop_infeed(self):
        self.ending=True
        self.pending.clear()

    def status(self,message):
        if self.label is not None:
            self.label.text=message

    def check_scene(self):
        if not self.app.is_running():
            raise InterruptedError("Isaac Sim closed")
        if (self.stage_context.get_stage_state() != omni.usd.StageState.OPENED
                or self.stage_context.get_stage_id() != self.stage_id):
            raise InterruptedError("Conveyor scene closed or replaced")
        if self.world.is_stopped():
            raise InterruptedError("Conveyor timeline stopped")
        if not self.sim.is_valid:
            raise RuntimeError("PhysX conveyor views became invalid while the scene was active")

    def wait_for_playback(self):
        self.check_scene()
        while self.gui and (self.pause_requested or not self.world.is_playing()):
            self.app.update()
            self.check_scene()

    def read_motion(self, watch=None):
        # The parent renders immediately before sampling the contact and body views.
        if self.gui:
            self.wait_for_playback()
        return super().read_motion(watch)

    def image(self):
        try:
            frame = super().image()
        except Exception:
            # A close can also arrive inside the RTX capture's Kit event pump.
            self.check_scene()
            raise
        self.wait_for_playback()
        return frame

    def step(self,target,jaw):
        self.wait_for_playback()
        if self.tick % 4 == 0:
            self.feed_step()
        if self.driving:
            self.belt_distance += SPEED * DT
        if self.tick % 8 == 0 and (self.gui or self.action_snapshot or self.preview):
            length=START_X-END_X
            for i,mark in enumerate(self.markers):
                x = END_X + ((length*i/len(self.markers)-self.belt_distance) % length)
                mark.Set(Gf.Vec3d(x,Y,TOP+.0002))
        super().step(target,jaw)
        if self.gui and self.trace is None:
            self.wait_for_playback()
        if self.action_snapshot and self.tick >= self.action_snapshot[0]:
            _,path=self.action_snapshot
            self.action_snapshot=None
            self.snapshot(path)

    def feed_step(self):
        # Two simulated presence sensors. The feeder needs occupancy only, never a category.
        xyz = self.bodies.get_transforms()[:, :3]
        on_belt = ((np.abs(xyz[:,1]-Y)<.075) & (xyz[:,2]>TOP-.006) & (xyz[:,2]<TOP+.061)
                   & (xyz[:,0]>=END_X-.01) & (xyz[:,0]<=START_X+.02))
        centers = xyz[on_belt,0]
        drive = not np.any(centers <= END_X+.038)
        if drive != self.driving:
            self.velocity.Set(Gf.Vec3f(-SPEED if drive else 0.,0,0))
            if drive and getattr(self, "early_scan", None) is not None:
                self.early_scan.belt_started()
            if drive and len(centers):
                # A stopped belt lets a resting body sleep. Restart contact solving
                # without changing the body's pose or velocity.
                self.bodies.wake_up(np.flatnonzero(on_belt).astype(np.uint32))
            self.driving = drive
        gap = float(INLET_X - centers.max()) if len(centers) else None
        if self.pending and not self.ending and (gap is None or gap >= PITCH):
            name, yaw, offset, color, mass = self.pending.popleft()
            j = self.names.index(name)
            ids = np.array([j], np.uint32)
            z = TOP+spec(name)[3]/2000+.002
            self.place(j,[INLET_X,Y+offset,z,0,0,math.sin(yaw/2),math.cos(yaw/2)])
            masses=self.bodies.get_masses().copy()
            masses[j]=mass
            self.bodies.set_masses(masses,ids)
            self.scene.visuals[name].CreateDisplayColorAttr([PALETTE[color]])
            self.displays[j].MakeVisible()
            self.feed_count += 1
            recipe = (variant(name), yaw, offset, color, mass)
            self.feed_hash.update(json.dumps([self.feed_count, recipe]).encode("ascii"))
            self.admissions[name] = self.tick
            self.entry_spacing[name] = gap
            self.max_on_belt = max(self.max_on_belt,len(centers)+1)
        else:
            self.max_on_belt = max(self.max_on_belt,len(centers))

    def begin_order(self):
        self.early_scan = None
        self._observe_next_hold = False
        self.ending = False
        self.feed_count = 0
        self.feed_hash = sha256()
        self.pending.clear()
        self.admissions.clear()
        self.entry_spacing.clear()
        self.max_on_belt = 0
        for display in self.displays:
            display.MakeInvisible()
        self.reset({})

    def unload(self,name):
        j=self.names.index(name)
        self.displays[j].MakeInvisible()
        self.place(j,[1.14+.058*(j%12),.64+.058*(j//12),.101+spec(name)[3]/2000,0,0,0,1])

    def place(self,j,pose):
        # PhysX tensor setters take a full-view buffer even for a single selected index.
        ids=np.array([j],np.uint32)
        poses=self.bodies.get_transforms().copy()
        poses[j]=pose
        self.bodies.set_transforms(poses,ids)
        self.bodies.set_velocities(np.zeros((len(poses),6),np.float32),ids)

    def snapshot(self,path):
        if self.preview is None:
            from isaacsim.sensors.experimental.rtx import CameraSensor
            stage=omni.usd.get_context().get_stage()
            camera=UsdGeom.Camera.Define(stage,"/World/LineOverview")
            camera.CreateFocalLengthAttr(23.)
            matrix=Gf.Matrix4d().SetLookAt(Gf.Vec3d(*EYE),Gf.Vec3d(*LOOK),Gf.Vec3d(0,0,1))
            camera.MakeMatrixXform().Set(matrix.GetInverse())
            self.preview=CameraSensor(str(camera.GetPath()),resolution=(540,960),annotators=["rgb"])
            for _ in range(8):
                self.world.render()
                self.wait_for_playback()
        try:
            self.save_preview(path)
        except Exception:
            self.check_scene()
            raise
        self.wait_for_playback()
