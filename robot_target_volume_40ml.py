"""Manual GUI for the validated 40 mL coarse-stop / gentle-retract strategy.

Open this file in Isaac Sim Script Editor and Run. Start, Pause and Reset
operate live 60 Hz liquid physics, not a recorded water animation. The old
20/30 mL demos and their checkpoints are never patched or replaced.
"""

import asyncio
import importlib.util
import json
import os
from pathlib import Path
import sys


INSTALL = Path(os.environ["ISAAC_FLUID_PROJECT_ROOT"])
INITIAL_SEED = 20291129
POST_CHECK_FRAMES = 0   # 回位后观察晚滴的帧数（60 帧/秒）。0 = 直接结束，120 = 完整验收。
SURFACE_EVERY_N_STEPS = 1
DEMO_ROOT = "/World/Latest40Pour"
OWNER = "latest40_gui"
WINDOW_TITLE = "40 mL - Latest calibrated pouring"
OUTPUT = INSTALL / "droplet_out" / "robot_target_volume_40ml"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    # Script Editor can rerun this file in a Kit process that has cached an older helper.
    exec(compile(Path(path).read_bytes(), str(path), "exec", dont_inherit=True), module.__dict__)
    return module


class Latest40Demo:
    def __init__(self, stage, session, rig, water, tube_op, cameras, helpers, epoch):
        import omni.usd
        self.stage, self.session, self.rig = stage, session, rig
        self.geometry, self.fluid = session.geometry, session.fluid
        self.water, self.tube_op, self.cameras, self.helpers = water, tube_op, cameras, helpers
        self._stage_id = omni.usd.get_context().get_stage_id()
        self._scene_epoch, self._closed, self.busy = epoch, False, False
        self._resetting = False
        self.visual_max_position_error_m = 0.0
        self.visual_max_orientation_error_rad = 0.0
        self.visual_max_grasp_error_m = 0.0
        self.visual_step_samples = 0
        self.saved_report = None
        self._last_saved_mode = None
        self._visual_error = None
        self.status_label = None
        visuals = _load("latest40_display_only", INSTALL / "assets/robot_testtube_pour/scripts/volume_visuals.py")
        self.visuals = visuals
        visuals.set_water_style(self, "training_blue")
        self.airborne = visuals.FlowParticles(self, session.env.spacing)
        initial_beaker_ml = (len(session.env.labels) - session.env.source_count) * session.env.particle_volume_ml
        self.guide = visuals.VolumeGuide(self, initial_beaker_ml)
        self.sync_visuals(force_surface=True)

    def _owns_scene(self):
        import omni.kit.app
        import omni.usd
        return (not self._closed and getattr(omni.kit.app, "_water_demo_owner", None) == OWNER
                and getattr(omni.kit.app, "_water_demo_epoch", None) == self._scene_epoch
                and omni.usd.get_context().get_stage_id() == self._stage_id
                and bool(self.stage.GetPrimAtPath(DEMO_ROOT)))

    def _require_current(self):
        if not self._owns_scene():
            raise RuntimeError("This panel belongs to a previous scene; run the 40 mL entry again.")

    def sync_visuals(self, force_surface=False):
        import numpy as np
        from pxr import UsdGeom, Vt
        self._require_current()
        source = float(self.session.controller.source_time(self.fluid.time))
        q = np.asarray(self.geometry.joint_positions(source), dtype=float)
        joint_values = {}
        for joint in self.rig.poser.joints:
            name = joint.prim_path.rsplit("/", 1)[-1]
            if not name.startswith("panda_joint") or not name[-1].isdigit():
                raise RuntimeError("Unexpected Franka joint name: " + name)
            joint_values[joint.prim_path] = float(q[int(name[-1]) - 1])
        self.rig.poser.chain.teleport_anchored({**joint_values, **self.rig.finger_states})
        pose = self.fluid.state_0.body_q.numpy()[self.fluid.tube_body]
        self.tube_op.Set(self.helpers._pose_matrix(pose[:3], pose[3:]))
        hand_world = UsdGeom.Xformable(self.rig.hand).ComputeLocalToWorldTransform(0)
        actual_position = np.asarray(hand_world.ExtractTranslation(), dtype=float)
        actual_rotation = np.asarray(hand_world, dtype=float)[:3, :3].T
        expected_position, expected_rotation = self.geometry.hand_fk(source)
        position_error = float(np.linalg.norm(actual_position - expected_position))
        angle_error = float(np.arccos(np.clip((np.trace(actual_rotation.T @ expected_rotation) - 1) / 2, -1, 1)))
        actual_tube_rotation = self.session.env._rotation_xyzw(pose[3:])
        hand_tcp = actual_position + actual_rotation @ np.array([0., 0., self.geometry.PANDA_HAND_TO_TCP])
        tube_tcp = pose[:3] + actual_tube_rotation @ np.array([0., 0., self.geometry.TUBE_LENGTH - self.geometry.TCP_BELOW_MOUTH])
        grasp_error = float(np.linalg.norm(hand_tcp - tube_tcp))
        self.visual_max_position_error_m = max(self.visual_max_position_error_m, position_error)
        self.visual_max_orientation_error_rad = max(self.visual_max_orientation_error_rad, angle_error)
        self.visual_max_grasp_error_m = max(self.visual_max_grasp_error_m, grasp_error)
        self.visual_step_samples += 1
        if position_error > 1e-4 or angle_error > 1e-3 or grasp_error > .003:
            raise RuntimeError(f"Visual robot differs from the actual liquid collider: position={position_error:.6g}, angle={angle_error:.6g}, grasp={grasp_error:.6g}")
        if force_surface or self.fluid._frame_index % SURFACE_EVERY_N_STEPS == 0:
            vertices, faces, normals = self.fluid.extract_surface()
            self.water.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(vertices))
            self.water.GetFaceVertexCountsAttr().Set(Vt.IntArray([3] * (len(faces) // 3)))
            self.water.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces))
            self.water.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals))
        self.airborne.update(self.fluid.positions(), self.fluid.labels, source)
        self.guide.update(40.0, float(self.session.metrics["received_ml"]))
        self._update_label()

    def _update_label(self):
        if self.status_label is None:
            return
        report = self.session.report()
        action_time = report.get("action_duration_s")
        action_text = f"{action_time:.3f} s" if action_time is not None else "in progress"
        error = float(self.session.metrics["received_ml"]) - 40.0
        peak = int(self.session.env.max_all_label_spilled_particles)
        phase = self.session.status.get("phase", "ready")
        mode_text = self.session.mode.upper()
        if self.session.mode == "complete":
            if report["post_target_steps"] < self.session.VALIDATION_POST_FRAMES:
                mode_text += " | PREVIEW"
            else:
                mode_text += " | PASS" if report["feasible"] else " | OUTSIDE LIMITS"
        self.status_label.text = (
            f"{mode_text} | {phase}\n"
            f"Received: {self.session.metrics['received_ml']:.3f} / 40.000 mL   Error: {error:+.3f} mL\n"
            f"Peak spill: {peak} particle(s) / allowed 1\n"
            f"Physics: {self.fluid.time:.3f} s | complete action: {action_text}\n"
            f"Post-check: {report['post_completed_steps']} / {report['post_target_steps']} frames"
        )

    def start(self):
        import omni.timeline
        self._require_current()
        self.session.start()
        if self.session.mode not in ("complete", "failed"):
            omni.timeline.get_timeline_interface().play()
        self._update_label()

    def pause(self):
        import omni.timeline
        self._require_current()
        self.session.pause()
        omni.timeline.get_timeline_interface().pause()
        self._update_label()

    def reset(self, seed=None):
        import omni.timeline
        self._require_current()
        if self.busy:
            raise RuntimeError("Wait for the current physics frame before Reset.")
        self._resetting = True
        try:
            timeline = omni.timeline.get_timeline_interface()
            timeline.pause()
            self.session.reset(seed=seed)
            self.fluid = self.session.fluid
            self.visual_max_position_error_m = 0.0
            self.visual_max_orientation_error_rad = 0.0
            self.visual_max_grasp_error_m = 0.0
            self.visual_step_samples = 0
            self._last_saved_mode = None
            self._visual_error = None
            self.saved_report = None
            timeline.set_current_time(0.0)
            self.sync_visuals(force_surface=True)
        finally:
            self._resetting = False

    def advance(self):
        self._require_current()
        if self.session.mode not in ("running", "observing"):
            return
        self.session.step()
        try:
            self.sync_visuals(force_surface=self.session.mode in ("complete", "failed"))
        except Exception as error:
            self._visual_error = type(error).__name__ + ": " + str(error)
            self.session.error = "Visual validation failed: " + self._visual_error
            self.session.mode = "failed"
            self.save_report()
            raise
        if self.session.mode in ("complete", "failed") and self._last_saved_mode != self.session.mode:
            self.save_report()
            self._last_saved_mode = self.session.mode

    def report(self):
        result = self.session.report()
        result.update({"entrypoint": "robot_target_volume_40ml.py", "visible_gui": True,
            "visual_robot_uses_actual_joint_path": True,
            "visual_max_position_error_m": self.visual_max_position_error_m,
            "visual_max_orientation_error_rad": self.visual_max_orientation_error_rad,
            "visual_max_grasp_error_m": self.visual_max_grasp_error_m,
            "visual_step_samples": self.visual_step_samples,
            "visual_error": self._visual_error,
            "original_20_30_versions_modified": False})
        if self._visual_error is not None:
            result.update(feasible=False, success=False)
        return result

    def save_report(self):
        from datetime import datetime, timezone
        OUTPUT.mkdir(parents=True, exist_ok=True)
        path = OUTPUT / ("gui_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + ".json")
        path.write_text(json.dumps(self.report(), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
        self.saved_report = str(path)
        print("Latest 40 mL result saved: " + str(path), flush=True)
        return self.report()

    def attach(self):
        import omni.kit.app
        import omni.timeline
        timeline = omni.timeline.get_timeline_interface()
        timeline.set_start_time(0.0)
        timeline.set_end_time(3600.0)
        timeline.set_time_codes_per_second(60)
        timeline.set_looping(False)
        self.stage.SetTimeCodesPerSecond(60)
        self.stage.SetFramesPerSecond(60)

        def on_update(_event):
            if not self._owns_scene():
                return
            if self.busy or not timeline.is_playing():
                return
            self.busy = True
            try:
                if self.session.mode in ("ready", "paused"):
                    self.session.start()
                self.advance()
                timeline.set_current_time(float(self.fluid.time))
                if self.session.mode in ("complete", "failed"):
                    timeline.pause()
            except Exception as error:
                self.session.pause()
                timeline.pause()
                print("40 mL GUI stopped: " + repr(error), flush=True)
                if self.status_label is not None:
                    self.status_label.text = "ERROR: " + str(error)
                raise
            finally:
                self.busy = False

        def on_timeline(event):
            if not self._owns_scene() or self._resetting:
                return
            kind = int(event.type)
            if kind == int(omni.timeline.TimelineEventType.PAUSE):
                self.session.pause()
                self._update_label()
            elif kind == int(omni.timeline.TimelineEventType.STOP):
                self.reset()

        omni.kit.app._robot_pour_update_sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(on_update, name="latest40 live liquid")
        omni.kit.app._robot_pour_timeline_sub = timeline.get_timeline_event_stream().create_subscription_to_pop(on_timeline, name="latest40 pause and reset")

    def show_controls(self):
        import omni.kit.app
        import omni.ui as ui
        from omni.kit.viewport.utility import get_active_viewport

        def view(name):
            self._require_current()
            viewport = get_active_viewport()
            if viewport is not None:
                viewport.camera_path = self.cameras[name]

        self.ui_callbacks = {"start": self.start, "pause": self.pause, "reset": self.reset}
        window = ui.Window(WINDOW_TITLE, width=485, height=340, position_x=25, position_y=400)
        with window.frame:
            with ui.VStack(spacing=7):
                ui.Label("Latest fixed 40 mL | tolerance +/-0.5 mL", height=24)
                self.status_label = ui.Label("Preparing...", height=112)
                with ui.HStack(height=34, spacing=6):
                    ui.Button("Start / Resume", clicked_fn=self.ui_callbacks["start"])
                    ui.Button("Pause", clicked_fn=self.ui_callbacks["pause"])
                    ui.Button("Reset", clicked_fn=self.ui_callbacks["reset"])
                with ui.HStack(height=28, spacing=6):
                    ui.Button("Overview", clicked_fn=lambda: view("overview"))
                    ui.Button("Pour close-up", clicked_fn=lambda: view("close"))
                with ui.HStack(height=28, spacing=6):
                    ui.Button("Blue water", clicked_fn=lambda: self.visuals.set_water_style(self, "training_blue"))
                    ui.Button("Clear water", clicked_fn=lambda: self.visuals.set_water_style(self, "clear"))
                ui.Label("24 s includes return home + 12 stable frames", height=20)
                ui.Label(f"Late-drop watch: {self.session.post_check_frames / 60:g} s after return", height=20)
        omni.kit.app._robot_pour_window = window
        self._update_label()


async def create_demo(attach=True):
    import omni.kit.app
    import omni.timeline
    import omni.usd
    from pxr import UsdGeom
    context = omni.usd.get_context()
    previous_stage = context.get_stage()
    previous = getattr(omni.kit.app, "_robot_testtube_demo", None)
    owned = previous is not None and hasattr(previous, "_owns_scene") and previous._owns_scene()
    if previous_stage is not None and not owned:
        # A new Kit stage includes render plumbing, editor cameras and a light.
        # Only an anonymous template containing these exact defaults is empty.
        defaults = {"/World": "Xform", "/World/PhysicsScene": "PhysicsScene",
                    "/Environment": "Xform", "/Environment/defaultLight": "DistantLight",
                    **{f"/OmniverseKit_{name}": "Camera" for name in ("Persp", "Front", "Top", "Right")}}
        meaningful = [p for p in previous_stage.Traverse()
                      if not str(p.GetPath()).startswith("/Render/") and str(p.GetPath()) != "/Render"
                      and defaults.get(str(p.GetPath())) != p.GetTypeName()]
        if not previous_stage.GetRootLayer().anonymous:
            meaningful.append(previous_stage.GetPseudoRoot())
        if meaningful:
            raise RuntimeError("Current scene is not an owned water demo. Open a new empty stage or a separate Isaac Sim instance before running this entry.")
    if owned and (getattr(previous, "busy", False) or getattr(previous, "_testing", False)):
        raise RuntimeError("Pause the current owned demo and finish its test before opening the new 40 mL entry.")
    helpers = _load("latest40_scene_helpers", INSTALL / "robot_testtube_pour.py")
    helpers._enable_dependencies()
    runtime = _load("latest40_live_session", INSTALL / "projects/pour_policy_upstream40_gui/live_session.py")
    omni.timeline.get_timeline_interface().pause()
    session = runtime.LiveSession(seed=INITIAL_SEED, record_directory=OUTPUT / "traces",
                                  post_check_frames=POST_CHECK_FRAMES)
    omni.kit.app._latest40_pending_session = session
    looks = _load("latest40_existing_looks", INSTALL / "droplet_milkcrown_newton_surface.py")
    if owned and hasattr(previous, "session") and hasattr(previous.session, "close"):
        previous.session.close()
    epoch = looks._begin_water_demo(OWNER)
    context.new_stage()
    stage = context.get_stage()
    stage_id = context.get_stage_id()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, DEMO_ROOT)
    root.GetPrim().SetCustomDataByKey("isaacFluidDemoOwner", OWNER)
    helpers.ROOT, helpers.TABLE_STYLE, helpers.RENDER_MODE = DEMO_ROOT, "white_matte", "RaytracedLighting"
    water, tube_op, _tube, _beaker, cameras = helpers._build_visuals(stage, session.geometry, looks)
    robots = _load("latest40_visual_robot", INSTALL / "assets/robot_testtube_pour/scripts/robot.py")

    def is_current():
        return (context.get_stage_id() == stage_id and getattr(omni.kit.app, "_water_demo_epoch", None) == epoch)

    rig = await robots.build(stage, DEMO_ROOT + "/Franka", helpers.ROBOT_BASE,
        session.geometry.TUBE_RADIUS + session.geometry.TUBE_THICKNESS, is_current=is_current)
    from pxr import Usd, UsdPhysics
    for prim in Usd.PrimRange(rig.root):
        if prim.IsA(UsdPhysics.Joint):
            UsdPhysics.Joint(prim).CreateJointEnabledAttr().Set(False)
    demo = Latest40Demo(stage, session, rig, water, tube_op, cameras, helpers, epoch)
    omni.kit.app._robot_testtube_demo = demo
    omni.kit.app._latest40_demo = demo
    omni.kit.app._latest40_pending_session = None
    if attach:
        demo.attach()
        demo.show_controls()
    print("Latest 40 mL GUI ready: gentle retract29 deg/s, coarse reserve8 mL; Start / Pause / Reset. Old20/30 files unchanged.", flush=True)
    return demo


def launch():
    import omni.kit.app
    previous = getattr(omni.kit.app, "_robot_pour_build_task", None)
    if previous is not None and not previous.done():
        raise RuntimeError("A water demo is already being prepared; wait before Run again.")
    task = asyncio.ensure_future(create_demo())
    omni.kit.app._robot_pour_build_task = task

    def report_failure(future):
        if not future.cancelled() and future.exception() is not None:
            pending = getattr(omni.kit.app, "_latest40_pending_session", None)
            if pending is not None:
                pending.close()
                omni.kit.app._latest40_pending_session = None
            print("Latest40 initialization failed: " + repr(future.exception()), flush=True)
    task.add_done_callback(report_failure)
    return task


def _entrypoint():
    try:
        import omni.kit.app
        in_kit = omni.kit.app.get_app().is_running()
    except Exception:
        in_kit = False
    if in_kit:
        launch()
        return
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": False, "width": 1280, "height": 800, "renderer": "RaytracedLighting"})
    try:
        task = launch()
        while app.is_running():
            app.update()
            if task.done():
                task.result()
    finally:
        app.close()


if __name__ == "__main__":
    _entrypoint()
