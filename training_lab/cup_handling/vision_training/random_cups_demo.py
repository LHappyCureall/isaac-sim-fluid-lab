"""Replay a random dry-cup order with the standalone Isaac Sim toolbar."""
import argparse
from pathlib import Path
import secrets
import sys


class OrderStopped(Exception):
    """The toolbar stopped PhysX during an order."""


class Playback:
    """Supply the cell's per-motion-step is_running check while servicing Kit's UI."""

    def __init__(self, app, timeline, world):
        self.app = app
        self.timeline = timeline
        self.world = world
        self.step = world.step
        self.reset = world.reset
        self.stopped = False

    def is_running(self):
        while self.app.is_running():
            if self.stopped or self.timeline.is_stopped():
                raise OrderStopped
            if self.timeline.is_playing():
                return True
            self.app.update()  # User pause: wait before advancing the next robot command.
        return False

    def render(self):
        self.world.render()
        # Kit dispatches toolbar actions inside render. Check before the next tensor read.
        if not self.is_running():
            raise InterruptedError('Isaac Sim closed')

    def on_stop(self, event):
        self.stopped = True


def rebind_after_stop(cell):
    """The Stop button destroys PhysX handles; reuse the stage and RGB camera."""
    import omni.physics.tensors as tensors
    import omni.usd
    from pxr import Usd

    context = omni.usd.get_context()
    robot = context.get_stage().GetPrimAtPath("/World/Franka")
    links = {p.GetName(): str(p.GetPath()) for p in Usd.PrimRange(robot)}
    fingers = [links[n] for n in ("panda_leftfinger", "panda_rightfinger")]
    cell.world.reset()
    view = tensors.create_simulation_view("numpy", backend="physx", stage_id=context.get_stage_id())
    view.set_subspace_roots("/")
    cell.simulation_view = view
    cell.arm = view.create_articulation_view(links["panda_link0"])
    for n in cell.cups:
        path = "/World/Cup" + n
        cell.cups[n] = view.create_rigid_body_view(path)
        cell.contact[n] = view.create_rigid_contact_view(path, fingers)


def play_orders(app, cell, case, camera, retry, model, name):
    import omni.timeline
    import omni.usd

    timeline = omni.timeline.get_timeline_interface()
    context = omni.usd.get_context()
    stage_id = context.get_stage_id()
    playback = Playback(app, timeline, cell.world)
    cell.world = playback
    cell.camera.world = playback
    cell.app = playback
    listener = timeline.get_timeline_event_stream().create_subscription_to_pop_by_type(
        int(omni.timeline.TimelineEventType.STOP), playback.on_stop, name="random cup demo stop")
    completed = 0
    try:
        # The initial World.reset() has already started playback.
        while app.is_running() and context.get_stage_id() == stage_id:
            if not timeline.is_playing():
                app.update()
                continue
            if playback.stopped or not cell.simulation_view.is_valid:
                rebind_after_stop(cell)
                playback.stopped = False
            try:
                row = cell.order(case, camera, retry, model)
                if not playback.is_running():
                    break
            except Exception:
                if not app.is_running() or context.get_stage_id() != stage_id:
                    break
                if playback.stopped or timeline.is_stopped():
                    continue
                raise
            completed += 1
            timeline.pause()
            timeline.commit()
            print("DEMO", name, case["seed"], "play", completed, "passed", row["passed"],
                  "placed", row["placed"], "tips", row["knocked"], flush=True)
            print("Order finished. Click the left Play triangle to replay this order.", flush=True)
    finally:
        listener.unsubscribe()


def gui(args):
    from adaptive_regrasp import digest, read
    from edge_trials import PROJECT, SDK, sources
    from random_orders import fixture
    import run_promoted_cups as trained
    from isaacsim import SimulationApp

    here = trained.HERE
    base = here / "models/edge_recovery_champion.json"
    if args.checkpoint:
        model, name = read(args.checkpoint), args.checkpoint.name
        if model.get("kind") not in {"rgb_fk_regrasp_mm_v1", "rgb_fk_position_regrasp_v1"}:
            raise ValueError("Unexpected checkpoint kind")
    elif base.is_file():
        signature = sources()
        signature.update({p.name: digest(p) for p in
                          (Path(trained.__file__), here / "train_random_cups.py", base)})
        root = SDK / "training_lab/runs/cup_handling/random_orders_clear_view"
        _, model, name = trained.state(root, base, signature)
    else:
        from train_random_cups import lineage
        base = here / "models/regrasp_candidate_20261202.json"
        signature = sources()
        for source in ("edge_trials.py", "edge_policy.py"):
            del signature[source]
        for p in (here / "train_random_cups.py", base):
            signature[p.name] = digest(p)
        root = SDK / "training_lab/runs/cup_handling/random_orders"
        _, model, name = lineage(root, signature, base)

    seed = secrets.randbits(32) if args.seed is None else args.seed
    case = fixture(seed, args.count or (1 + seed % 5))
    app = SimulationApp({"headless": False, "width": 960, "height": 640, "renderer": "RayTracedLighting",
                         "extra_args": ["--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
                                        "--/exts/isaacsim.core.simulation_manager/default_engine=physx"]})
    code = 1
    try:
        from edge_policy import EdgeCupCell

        jaw = read(PROJECT / "projects/franka_cup_cell/policy.json")["jaw_mm"]
        cell = EdgeCupCell(app, False, jaw)
        play_orders(app, cell, case, read(here / "models/camera_model.json"),
                    read(here / "models/retry_model.json")["threshold_n"], model, name)
        code = 0
    except Exception:
        import traceback
        traceback.print_exc()
    finally:
        app.close(exit_code=code)


def main():
    if "--demo" not in sys.argv[1:] or "--headless" in sys.argv[1:]:
        from run_promoted_cups import main as train_or_evaluate

        return train_or_evaluate()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--count", type=int, choices=range(1, 6))
    parser.add_argument("--checkpoint", type=Path)
    gui(parser.parse_args())


if __name__ == "__main__":
    main()
