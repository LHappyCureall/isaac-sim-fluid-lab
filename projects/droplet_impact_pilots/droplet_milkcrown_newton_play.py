# Milk crown with Newton, driven by the Isaac Sim timeline.
#
# Window > Script Editor > open this file > Run.
# The cup appears and waits. Press Play to start, Pause to freeze, Stop to
# return to the drop above the film. The solver is the same implicit MPM as
# droplet_milkcrown_newton.py. Knobs in that file are the ones used here.
#
# Play and Stop do nothing in droplet_milkcrown_newton.py because that script
# steps on every viewport redraw and never reads the timeline.

import importlib.util
import os
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "droplet_milkcrown_newton",
    Path(os.environ["ISAAC_FLUID_PROJECT_ROOT"]) / "droplet_milkcrown_newton.py",
)
crown = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(crown)


def _positions(example):
    from pxr import Vt

    return Vt.Vec3fArray.FromNumpy(example.state_0.particle_q.numpy().astype("float32"))


def _run():
    import omni.kit.app
    import omni.timeline
    import omni.usd
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("Open a stage in Isaac Sim before running this script.")

    # The other script steps forever. Drop that callback before building this one.
    for name in ("_newton_crown_sub", "_newton_play_sub", "_newton_play_update_sub"):
        previous = getattr(omni.kit.app, name, None)
        if previous is not None:
            previous.unsubscribe()
            setattr(omni.kit.app, name, None)

    timeline = omni.timeline.get_timeline_interface()
    timeline.stop()
    timeline.set_current_time(0.0)
    timeline.set_looping(False)
    # Long on purpose. Each solver step takes seconds of wall clock, so a
    # 3 second timeline would hit Stop before the drop lands. The liquid
    # itself still ends at DURATION, then this script pauses.
    timeline.set_end_time(600.0)

    crown._add_lights(stage)
    crown._add_wood_table(stage)
    for path in ("/World/droplet", "/World/Cup", "/World/particleSystem"):
        prim = stage.GetPrimAtPath(path)
        if prim.IsValid():
            prim.SetActive(False)

    args = crown.Example.create_parser().parse_args([])
    example = crown.Example(crown._KitViewer(), args)
    # The solver attaches collider_ids and other scratch arrays on the first step.
    # State.assign then refuses to copy back onto that grown state, so keep only
    # the particle fields that define the drop at rest.
    wp = crown.wp
    rest = {
        "particle_q": wp.clone(example.state_0.particle_q),
        "particle_qd": wp.clone(example.state_0.particle_qd),
        "particle_Jp": wp.clone(example.state_0.mpm.particle_Jp),
        "particle_qd_grad": wp.clone(example.state_0.mpm.particle_qd_grad),
        "particle_elastic_strain": wp.clone(example.state_0.mpm.particle_elastic_strain),
        "particle_stress": wp.clone(example.state_0.mpm.particle_stress),
    }

    root = "/World/NewtonCrown"
    if stage.GetPrimAtPath(root).IsValid():
        stage.RemovePrim(root)

    cup_points, cup_faces = crown._cup_mesh(args.cup_radius, args.cup_height, crown.CUP_THICKNESS)
    glass = UsdGeom.Mesh.Define(stage, f"{root}/Glass")
    glass.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(cup_points))
    glass.CreateFaceVertexCountsAttr(Vt.IntArray([3] * (len(cup_faces) // 3)))
    glass.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(cup_faces.astype("int32")))
    glass.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.0, 0.0, 0.0)]))
    glass.CreateDisplayOpacityAttr(Vt.FloatArray([crown.GLASS_OPACITY]))
    glass.CreateDoubleSidedAttr(True)
    UsdShade.MaterialBindingAPI.Apply(glass.GetPrim()).Bind(
        crown._omnipbr(stage, "/World/Looks/NewtonGlass", (0.0, 0.0, 0.0), crown.GLASS_OPACITY, 0.0, 1.0)
    )
    UsdGeom.PrimvarsAPI(glass.GetPrim()).CreatePrimvar(
        "doNotCastShadows", Sdf.ValueTypeNames.Bool
    ).Set(True)

    color = Gf.Vec3f(*crown.LIQUID_COLOR)
    proto = UsdGeom.Sphere.Define(stage, f"{root}/Sphere")
    proto.CreateRadiusAttr(float(example.particle_spacing * 0.5 * crown.SPHERE_SCALE))
    proto.CreateDisplayColorAttr(Vt.Vec3fArray([color]))
    UsdShade.MaterialBindingAPI.Apply(proto.GetPrim()).Bind(
        crown._omnipbr(stage, "/World/Looks/NewtonLiquid", crown.LIQUID_COLOR, 1.0, 0.15, 0.6)
    )
    instancer = UsdGeom.PointInstancer.Define(stage, f"{root}/Liquid")
    instancer.CreatePrototypesRel().AddTarget(proto.GetPath())
    instancer.CreateProtoIndicesAttr(Vt.IntArray([0] * len(example.state_0.particle_q)))
    instancer.CreatePositionsAttr(_positions(example))

    playing = {"on": False}
    busy = {"on": False}
    # Movie Capture does not leave the timeline in Play. It calls set_current_time
    # once per saved frame. Step once for each forward move, including that scrub.
    clock = {"t": timeline.get_current_time()}

    def _show():
        instancer.GetPositionsAttr().Set(_positions(example))

    def _restore(state):
        state.particle_q.assign(rest["particle_q"])
        state.particle_qd.assign(rest["particle_qd"])
        state.mpm.particle_Jp.assign(rest["particle_Jp"])
        state.mpm.particle_qd_grad.assign(rest["particle_qd_grad"])
        state.mpm.particle_elastic_strain.assign(rest["particle_elastic_strain"])
        state.mpm.particle_stress.assign(rest["particle_stress"])

    def _reset():
        _restore(example.state_0)
        _restore(example.state_1)
        example.sim_time = 0.0
        clock["t"] = timeline.get_current_time()
        _show()
        print("Newton crown is back at the start.", flush=True)

    def _step_if_time_moved():
        if busy["on"]:
            return
        t = timeline.get_current_time()
        if t + 1.0e-8 < clock["t"]:
            _reset()
            return
        if t <= clock["t"] + 1.0e-8 or example.sim_time >= crown.DURATION:
            return
        clock["t"] = t
        busy["on"] = True
        try:
            example.step()
            _show()
            if example.sim_time >= crown.DURATION and timeline.is_playing():
                playing["on"] = False
                timeline.pause()
                print(f"Newton crown finished at t={example.sim_time:.3f}s", flush=True)
        finally:
            busy["on"] = False

    def _on_timeline(event):
        kind = int(event.type)
        if kind == int(omni.timeline.TimelineEventType.PLAY):
            if example.sim_time >= crown.DURATION:
                _reset()
            playing["on"] = True
            print("Play: Newton crown is stepping.", flush=True)
        elif kind == int(omni.timeline.TimelineEventType.PAUSE):
            playing["on"] = False
            print(f"Pause at t={example.sim_time:.3f}s", flush=True)
        elif kind == int(omni.timeline.TimelineEventType.STOP):
            playing["on"] = False
            _reset()
        elif kind == int(omni.timeline.TimelineEventType.CURRENT_TIME_CHANGED):
            _step_if_time_moved()

    def _on_update(_event):
        _step_if_time_moved()

    crown._aim_camera(stage)
    omni.kit.app._newton_play_sub = timeline.get_timeline_event_stream().create_subscription_to_pop(
        _on_timeline, name="newton crown play"
    )
    omni.kit.app._newton_play_update_sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
        _on_update, name="newton crown play step"
    )
    print(
        "Newton crown is waiting. Press Play to start, Pause to freeze, Stop to go back to the start. "
        f"It pauses itself at {crown.DURATION:.2f}s. Movie Capture advances one solver step per saved frame. "
        "Do not Run droplet_milkcrown_newton.py in this stage.",
        flush=True,
    )


if __name__ == "__main__":
    _run()
