"""Start an independent Isaac Sim window for keyboard air hockey."""
import argparse
import os
import sys
import time
from collections import deque
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--test", choices=["physics", "ui"], help="Run the local acceptance checks and exit")
parser.add_argument("--test-output", type=Path, help="New JSON file for test results")
parser.add_argument("--vision",action="store_true",help="Track the puck with overhead RGB")
parser.add_argument("--no-record", action="store_true", help="Play the fixed opponent without storing local human points")
parser.add_argument("--record-dir", type=Path, help="Local human session directory (vision mode)")
parser.add_argument("--sensitivity", type=float, default=1.0, metavar="0.5..2.0",
                    help="Scale keyboard acceleration and braking (default: 1.0)")
args = parser.parse_args()
if not 0.5 <= args.sensitivity <= 2.0:
    parser.error("--sensitivity must be between 0.5 and 2.0")
from isaacsim import SimulationApp

headless = args.test == "physics"
app = SimulationApp({"headless": headless, "hide_ui": headless, "disable_viewport_updates": headless,
                     "width": 1024, "height": 700, "window_width": 1280, "window_height": 860,
                     "renderer": "RayTracedLighting", "extra_args": [
                         "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
                         "--/exts/isaacsim.core.simulation_manager/default_engine=physx"] + ([
                         "--/app/asyncRendering=false","--/app/hydraEngine/waitIdle=true",
                         "--/app/updateOrder/checkForHydraRenderComplete=1000"] if args.vision else [])})
import carb.input
import omni.appwindow
import omni.ui as ui
import omni.usd
from omni.kit.viewport.utility import get_active_viewport
from hockey_match import Match, DT


# All input pulses are measured in fixed physics steps, independent of rendering.
MISSED_TAP_TICKS = round(.025 / DT)
BUTTON_NUDGE_TICKS = round(.075 / DT)


class Controls:
    def __init__(self, match):
        self.match = match
        self.queue = deque()
        self.input = carb.input.acquire_input_interface()
        self.app_window = omni.appwindow.get_default_app_window()
        self.keyboard = self.app_window.get_keyboard()
        key = carb.input.KeyboardInput
        self.directions = ((key.W,key.UP), (key.S,key.DOWN), (key.A,key.LEFT), (key.D,key.RIGHT))
        self.direction_index = {k: i for i, pair in enumerate(self.directions) for k in pair}
        self.preferred_direction = [None, None]
        self.unsampled = set()
        self.pulse_ticks = [0] * 4
        self.last_axes = (0, 0)
        self.move_buttons = {}
        self.actions = {key.ENTER: "serve", key.P: "pause", key.R: "faceoff", key.N: "restart"}
        self.actions[key.F] = "robot_serve"
        self.sub = self.input.subscribe_to_keyboard_events(self.keyboard,self.key_event)
        self.window = ui.Window("Air Hockey | Match", width=570, height=195)
        with self.window.frame:
            with ui.VStack(spacing=4, style={"font_size":16}):
                with ui.HStack(height=24):
                    self.score = ui.Label("", width=200, style={"font_size":21})
                    self.state = ui.Label("")
                self.hint = ui.Label("", height=20)
                with ui.HStack(height=28, spacing=4):
                    buttons = [("Serve [Enter]","serve"),("Franka opens [F]", "robot_serve"),("Pause [P]","pause"),
                               ("Face-off [R]","faceoff"),("New match [N]","restart")]
                    for title,action in buttons:
                        ui.Button(title,clicked_fn=lambda cmd=action: self.queue.append(cmd))
                with ui.HStack(height=28, spacing=4):
                    for label, direction in (("Left [A]", 2), ("Forward [W]", 0),
                                              ("Back [S]", 1), ("Right [D]", 3)):
                        self.move_buttons[direction] = ui.Button(label, clicked_fn=lambda i=direction: self.nudge(i))
                self.player_status = ui.Label("", height=20)
                self.learning_status = ui.Label("", height=18) if hasattr(match,"journal") else None
        # Dock under the viewport so the panel cannot obscure the playing surface.
        view = ui.Workspace.get_window("Viewport")
        if view is not None:
            self.window.dock_in(view, ui.DockPosition.BOTTOM, .23)
        self.refresh()

    def key_event(self,event):
        direction = self.direction_index.get(event.input)
        if direction is not None and self.match.phase == "live" and self.app_window.is_focused():
            if event.type == carb.input.KeyboardEventType.KEY_PRESS:
                opposite = direction ^ 1
                self.unsampled.difference_update(self.directions[opposite])
                self.unsampled.add(event.input)
                self.preferred_direction[direction // 2] = direction
                self.pulse_ticks[direction] = self.pulse_ticks[opposite] = 0
            elif event.type == carb.input.KeyboardEventType.KEY_RELEASE and event.input in self.unsampled:
                # A whole tap can arrive between two render frames.
                self.unsampled.discard(event.input)
                self.nudge(direction, MISSED_TAP_TICKS)
        action = self.actions.get(event.input)
        if action and event.type == carb.input.KeyboardEventType.KEY_PRESS:
            self.queue.append(action)
        return True

    def clear_movement(self):
        self.unsampled.clear()
        self.preferred_direction[:] = [None, None]
        self.pulse_ticks[:] = [0] * 4
        self.last_axes = (0, 0)

    def nudge(self, direction, ticks=BUTTON_NUDGE_TICKS):
        if self.match.phase == "live":
            self.pulse_ticks[direction ^ 1] = 0
            self.pulse_ticks[direction] = ticks

    def dispatch(self):
        while self.queue:
            getattr(self.match,self.queue.popleft())()
            self.clear_movement()

    def axes(self):
        if not self.app_window.is_focused():
            self.clear_movement()
            return self.last_axes
        held = {k for k in self.direction_index if self.input.get_keyboard_value(self.keyboard, k) > .5}
        self.unsampled.difference_update(held)
        active = [any(k in held for k in pair) for pair in self.directions]
        for first in (0, 2):
            second = first + 1
            if active[first] or active[second]:
                # Physical keys take priority over a queued tap or panel click.
                self.pulse_ticks[first] = self.pulse_ticks[second] = 0
                newest = self.preferred_direction[first // 2]
                if active[first] and active[second] and newest is not None:
                    active[newest ^ 1] = False
            else:
                active[first] = self.pulse_ticks[first] > 0
                active[second] = self.pulse_ticks[second] > 0
        forward, back, left, right = active
        self.last_axes = (forward-back, right-left)
        return self.last_axes

    def advance_pulses(self):
        for i, ticks in enumerate(self.pulse_ticks):
            if ticks:
                self.pulse_ticks[i] = ticks - 1

    def refresh(self):
        game = self.match
        visual_state = getattr(game,"tracking_status","")
        self.score.text = f"You  {game.scores[0]}    -    {game.scores[1]}  Franka"
        self.state.text = f"{game.phase.upper()}   |   Contacts this point: you {game.hit_counts[0]}, Franka {game.hit_counts[1]}"
        self.hint.text = "Paused. Press P to continue." if game.phase == "paused" else (game.notice+"  "+visual_state).strip()
        forward, side = self.last_axes
        movement = " ".join(s for s in (("W" if forward > 0 else "S" if forward < 0 else ""),
                                        ("D" if side > 0 else "A" if side < 0 else "")) if s)
        side_cm = float(game.player.get_transforms()[0, 1]) * 100
        self.player_status.text = f"Orange paddle: {movement or 'idle'}    |    Side: {side_cm:+.1f} cm"
        if self.learning_status:
            action = getattr(game, "action", None) or "waiting"
            if game.learner:
                n = sum(count for wins, count in game.learner.counts.values())
                reason = getattr(game, "reason", None)
                why = {"exploit": "preferred", "explore": "exploring",
                       "explore_after_losses": "switch after 2 losses"}.get(reason, "")
                tactic = f"{action} ({why})" if why else action
                self.learning_status.text = f"Local learning ON  |  Scored points: {n}  |  {tactic}"
            else:
                self.learning_status.text = f"Fixed opponent  |  {action}"

    def close(self):
        self.input.unsubscribe_to_keyboard_events(self.keyboard,self.sub)
        self.window.destroy()


class FrameClock:
    """Render once per frame and advance live physics in fixed substeps."""
    def __init__(self):
        self.previous = time.perf_counter()
        self.budget = 0.

    def frame(self, match, controls):
        now = time.perf_counter()
        elapsed, self.previous = min(now-self.previous, .1), now
        if match.world.is_stopped():
            # Kit's global Stop destroys tensor handles. Rebind to this match's existing scene.
            match.bind_physics()
            self.budget = 0.
        elif not match.world.is_playing():
            # Translate a native timeline pause to the game pause state.
            if match.phase == "live":
                match.pause()
            match.world.play()
        controls.dispatch()
        if match.phase == "live":
            self.budget = min(self.budget+elapsed, .1)
            while self.budget >= DT and match.phase == "live":
                match.step(*controls.axes())
                controls.advance_pulses()
                self.budget -= DT
        else:
            self.budget = 0.
            controls.clear_movement()
        if match.phase in ("goal", "dead"):
            # The old point has been journaled. A scorer changes service to
            # the conceding side; an unscored dead ball repeats the same serve.
            end_notice = match.notice
            match.serve()
            match.notice = f"{end_notice} {match.notice}"
            self.budget = 0.
            controls.clear_movement()
        controls.refresh()
        match.world.render()
        remaining = 1/60 - (time.perf_counter()-now)
        if remaining > 0:
            time.sleep(remaining)


def run():
    if args.vision:
        from hockey_learning import read_profile
        from hockey_guard import load_guard
        from hockey_fast_defense import FastDefenseMatch
        match = FastDefenseMatch.from_checkpoint(Path(__file__).with_name('hockey_vision_policy.json'))
        defaults = read_profile(Path(__file__).with_name("hockey_point_policy.json"))
        defaults.update(load_guard(Path(__file__).with_name("hockey_serve_policy.json")))
        record_dir = None
        if not args.test and not args.no_record:
            record_dir = args.record_dir or Path(os.environ.get("HOCKEY_RECORD_DIR",
                Path(__file__).resolve().parents[2]/"droplet_out/franka_air_hockey/human_sessions"))
        match.configure(defaults, record_dir)
        if match.journal:
            print(f"Human point recording: {match.journal.path}", flush=True)
    else:
        match = Match()
    match.keyboard_sensitivity = args.sensitivity
    controls = None
    if not headless:
        viewport = get_active_viewport()
        if viewport is None:
            raise RuntimeError("Isaac Sim did not create a viewport")
        viewport.camera_path = "/World/PlayerCamera"
        for name in ("Stage","Property","Content","Console","Layer"):
            panel = ui.Workspace.get_window(name)
            if panel is not None:
                panel.visible = False
        controls = Controls(match)
        for _ in range(6):
            match.world.render()
    try:
        if args.test:
            if args.vision:
                from check_hockey_vision_ui import acceptance
            else:
                from check_hockey_match import acceptance
            acceptance(match,controls,args.test_output,FrameClock)
            return
        stage_id = omni.usd.get_context().get_stage_id()
        clock = FrameClock()
        print("MATCH_READY   Orange paddle: WASD/arrows. Enter: serve. P: pause. R: face-off.", flush=True)
        while app.is_running() and omni.usd.get_context().get_stage_id() == stage_id:
            clock.frame(match, controls)
    finally:
        if args.vision:
            match.close_recording()
        if controls:
            controls.close()

status = 0
try:
    run()
except Exception:
    import traceback
    traceback.print_exc()
    status = 1
finally:
    app.close(exit_code=status)
sys.exit(status)
