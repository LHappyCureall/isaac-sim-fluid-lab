"""Smoke test of the playable RGB opponent and the standard keyboard path."""
import json
import time

import numpy as np


def rendered_paddle_x(game, path):
    """Measure orange paddle pixels in the real player view, independent of PhysX."""
    from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
    from PIL import Image

    view = get_active_viewport()
    assert str(view.camera_path) == "/World/PlayerCamera"
    if path.exists():
        raise FileExistsError(path)
    for _ in range(8):
        game.world.render()
    capture = capture_viewport_to_file(view, str(path.resolve()))
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        game.world.render()
        try:
            with Image.open(path) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=float)
            break
        except OSError:
            continue
    else:
        raise RuntimeError(f"Viewport capture did not finish: {path}")
    red, green, blue = np.moveaxis(rgb, -1, 0)
    orange = (red > 140) & (green < .86*red) & (blue < .64*red)
    orange[:len(orange)//2] = False
    _, xs = np.where(orange)
    assert len(xs) > 90, "Orange player paddle missing from the player view"
    return float(np.median(xs))


def acceptance(game, controls, dest, clock_type):
    from hockey_match import DT
    if controls is None:
        raise ValueError("Use --vision --test ui for the keyboard test, or train_hockey_vision.py for headless trials")
    import carb.input
    kb = carb.input.KeyboardInput
    event = carb.input.KeyboardEventType
    provider = carb.input.acquire_input_provider()
    def key(keycode, down):
        provider.buffer_keyboard_key_event(controls.keyboard, event.KEY_PRESS if down else event.KEY_RELEASE, keycode, 0)
        game.world.render()
        controls.dispatch()
    def tap(keycode):
        key(keycode, True)
        key(keycode, False)

    def side_m():
        return float(game.player.get_transforms()[0, 1])

    def advance(clock, ticks):
        until = game.round_steps + ticks
        deadline = time.monotonic() + 10
        while game.round_steps < until and time.monotonic() < deadline:
            clock.frame(game, controls)
        assert game.round_steps >= until

    import omni.appwindow
    omni.appwindow.get_default_app_window().focus()
    for _ in range(4):
        game.world.render()
    game.restart()
    tap(kb.ENTER)
    clock = clock_type()
    lateral = {}
    screen_delta = {}
    if dest:
        pixel = rendered_paddle_x(game, dest.with_name(dest.stem + "_center.png"))
    for code, sign in ((kb.A, -1), (kb.D, 1)):
        before = side_m()
        key(code, True)
        advance(clock, 42)
        key(code, False)
        advance(clock, 40)
        delta = side_m() - before
        assert sign*delta > .025, (str(code), before, side_m())
        lateral[str(code)] = delta
        if dest:
            label = "left" if sign < 0 else "right"
            new_pixel = rendered_paddle_x(game, dest.with_name(dest.stem + "_" + label + ".png"))
            screen_delta[label] = new_pixel - pixel
            assert sign*screen_delta[label] > 12, screen_delta
            pixel = new_pixel
    # A tap pressed and released between simulation frames also moves the paddle.
    before = side_m()
    tap(kb.A)
    advance(clock, 80)
    lateral["short_A"] = side_m() - before
    assert -.018 < lateral["short_A"] < -.001, lateral
    for direction, sign, label in ((3, 1, "button_D"), (2, -1, "button_A")):
        before = side_m()
        controls.move_buttons[direction].call_clicked_fn()
        advance(clock, 80)
        lateral[label] = side_m() - before
        assert .012 < sign*lateral[label] < .055, lateral

    # Compare at the same top speed, with actual Kit events and measured PhysX
    # positions at 240 Hz. This measures simulation response after input delivery.
    def input_step():
        game.step(*controls.axes())
        controls.advance_pulses()
        return side_m()

    def fresh_point():
        game.restart()
        tap(kb.ENTER)

    def response():
        fresh_point()
        key(kb.D, True)
        speed_ticks = None
        previous = side_m()
        for tick in range(1, 43):
            current = input_step()
            if speed_ticks is None and (current - previous) / DT >= .52 * .99:
                speed_ticks = tick
            previous = current
        key(kb.D, False)
        released = side_m()
        stop_ticks = None
        for tick in range(1, 45):
            current = input_step()
            if stop_ticks is None and abs(current - previous) < 1e-6:
                stop_ticks = tick
            previous = current
        assert speed_ticks and stop_ticks
        return {"speed_99_ms": 1000 * DT * speed_ticks, "stopped_ms": 1000 * DT * stop_ticks,
                "release_travel_mm": 1000 * (side_m() - released)}

    sensitivity = game.keyboard_sensitivity
    game.keyboard_sensitivity = None
    try:
        legacy = response()
    finally:
        game.keyboard_sensitivity = sensitivity
    responsive = response()
    assert responsive["speed_99_ms"] < legacy["speed_99_ms"] and responsive["stopped_ms"] < legacy["stopped_ms"]
    assert responsive["release_travel_mm"] < .3 * legacy["release_travel_mm"]

    fresh_point()
    key(kb.A, True)
    for _ in range(40):
        input_step()
    key(kb.D, True)
    assert controls.axes() == (0, 1)  # A is still down when D arrives.
    previous = side_m()
    for reverse_tick in range(1, 15):
        current = input_step()
        if current > previous + 1e-6:
            break
        previous = current
    else:
        raise AssertionError("Player did not reverse direction")
    key(kb.D, False)
    assert controls.axes() == (0, -1)
    key(kb.A, False)

    fresh_point()
    assert game.phase == "live"
    key(kb.W, True)
    assert controls.axes() == (1, 0)
    clock = clock_type()
    start = time.perf_counter()
    pressing = True
    crossed = False
    seen_samples = 0
    frames = 0
    previous_sample = None
    try:
        while time.perf_counter()-start < 18 and game.phase=="live" and game.round_steps*DT < 3.:
            clock.frame(game, controls)
            frames += 1
            if game.sample_tick != previous_sample:
                seen_samples += int(game.observation is not None)
                previous_sample = game.sample_tick
            if pressing and game.hit_counts[0]:
                key(kb.W, False)
                pressing = False
            if game.hit_counts[1] and game.puck.get_transforms()[0,0]>.565 and game.puck.get_velocities()[0,0]>.05:
                crossed = True
                break
    finally:
        if pressing:
            key(kb.W, False)
    wall = time.perf_counter()-start
    result = {"lateral_displacement_m": lateral, "rendered_displacement_px": screen_delta,
              "sim_s":game.round_steps*DT, "wall_s":wall, "display_frames":frames,
              "rgb_samples_seen_by_display":seen_samples, "contacts":game.hit_counts.copy(),
              "returned_across_center":crossed, "rally_end":game.phase}
    result["player_response"] = {"sensitivity": sensitivity, "previous": legacy, "adjusted": responsive,
                                 "overlapping_reverse_ms": 1000 * DT * reverse_tick}
    if game.phase != "live":
        tap(kb.ENTER)
    tap(kb.P)
    assert game.phase == "paused"
    pose = game.puck.get_transforms().copy()
    for _ in range(5):
        clock.frame(game, controls)
    assert np.array_equal(pose,game.puck.get_transforms())
    tap(kb.P)
    assert game.phase == "live"
    tap(kb.R)
    assert game.phase == "ready" and game.sample_tick is None and len(game.seen)==0
    result["pause_resume_faceoff"] = True
    # Exercise the same recorder as human games in an isolated temporary directory.
    import tempfile
    from pathlib import Path
    from hockey_match import position, PUCK_HOME, ROBOT_PUCK_HOME

    def force_terminal(xyz, velocity, phase):
        game.puck.set_transforms(position(*xyz), game.index)
        game.puck.set_velocities(np.array([[*velocity,0.,0.,0.]], np.float32), game.index)
        for _ in range(60):
            game.step()
            if game.phase != "live":
                break
        assert game.phase == phase and not game.point_open, (game.phase, game.scores)

    def automatic_serve(server, spot):
        previous = game.point_number
        score = game.scores.copy()
        clock.frame(game, controls)
        assert game.phase == "live" and game.point_open and game.point_number == previous + 1
        assert game.server == server and game.scores == score and not game.seen
        assert np.allclose(game.puck.get_transforms()[0,:3], spot, atol=.0001)
        assert np.allclose(game.puck.get_velocities(), 0., atol=.0001)

    with tempfile.TemporaryDirectory(dir=dest.parent if dest else None) as temp:
        game.configure(game.defaults, temp)
        tap(kb.N)
        tap(kb.F)
        assert game.server == "Franka" and game.phase == "live"
        for _ in range(720):
            game.step(0,1)
            if not game.point_open:
                break
        if game.point_open:
            game.faceoff()
        first = game.last_point
        assert first["swings"] >= 1 and first["contacts"][1] and first["outgoing_velocity_xy_m_s"]
        tap(kb.N)
        tap(kb.ENTER)
        # Independent scoring fixture; no strategy is credited for this own goal.
        force_terminal((.240, .04, .1062), (-.45,0.,0.), "goal")
        assert game.scores == [1,0] and game.last_point["outcome"] == "loss" and game.last_point["action"] is None
        automatic_serve("Franka", ROBOT_PUCK_HOME)
        for _ in range(480):
            game.step()
            if game.hit_counts[1] and game.puck.get_transforms()[0,0] > .565:
                break
        assert game.point_open and game.hit_counts[1] and game.puck.get_transforms()[0,0] > .565
        force_terminal((.832,.078,.1062), (.45,0.,0.), "goal")
        assert game.scores == [1,1] and game.last_point["outcome"] == "win"
        # F cannot take service from the player, even before the frame auto-serves.
        tap(kb.F)
        assert game.phase == "goal"
        automatic_serve("player", PUCK_HOME)
        result["conceding_side_serves"] = {"after_1_0":"Franka", "robot_hit_across_center":True,
                                           "after_1_1":"player", "wrong_side_F_blocked":True}
        score_before = game.scores.copy()
        counted_before = sum(n for wins, n in game.learner.counts.values())
        force_terminal((.65,0.,.1062), (0.,0.,1.5), "dead")
        assert game.last_point["dead_reason"] == "Puck flew off the rink"
        automatic_serve("player", PUCK_HOME)
        replay_number = game.point_number
        assert game.scores == score_before and sum(n for wins, n in game.learner.counts.values()) == counted_before
        key(kb.W, True)
        try:
            for _ in range(60):
                clock.frame(game,controls)
                if game.hit_counts[0]:
                    break
            assert game.hit_counts[0] and game.point_number == replay_number
        finally:
            key(kb.W, False)
        tap(kb.P)
        tap(kb.R)
        tap(kb.F)
        assert game.phase == "ready" and game.next_server == "player"
        result["flyout_auto_reserve"] = {"score_before":score_before, "score_after":game.scores.copy(),
                                          "learning_count_delta":0,"fresh_player_hit":True}
        tap(kb.N)
        tap(kb.F)
        for _ in range(240):
            game.step()
            if game.action is not None:
                break
        assert game.point_open and game.action is not None
        counted_before = sum(n for wins, n in game.learner.counts.values())
        force_terminal((.65,0.,.1062), (0.,0.,1.5), "dead")
        automatic_serve("Franka", ROBOT_PUCK_HOME)
        assert sum(n for wins, n in game.learner.counts.values()) == counted_before
        tap(kb.R)
        log = game.journal.path
        game.close_recording()
        points = [json.loads(line) for line in (log/"points.jsonl").read_text().splitlines()]
        events = [json.loads(line) for line in (log/"events.jsonl").read_text().splitlines()]
        assert len(points)==7 and len({r["point"] for r in points})==7
        assert [r["outcome"] for r in points[1:]] == ["loss","win","dead","aborted","dead","aborted"]
        starts = [(e["point"],e["server"]) for e in events if e["event"] == "point_start"]
        assert starts == [(r["point"],r["server"]) for r in points]
        assert [r["server"] for r in points] == ["Franka","player","Franka","player","player","Franka","Franka"]
        assert {"robot_faceoff","point_start","swing","sample","contact","impact","after_robot_contact","point_end"} <= {e["event"] for e in events}
        assert first["impacts"][0]["peak_normal_n"] > 0 and first["impacts"][0]["normal_impulse_ns"] > 0
        result["recording_fixture"] = {"points":len(points), "serve_action":first["action"],
                                       "real_robot_contacts":first["contacts"][1], "serve_result":first["outcome"],
                                       "first_impact":first["impacts"][0],"uncredited_loss":True, "paused_reset_aborted":True}
    if dest:
        with dest.open("x", encoding="utf8") as out:
            json.dump(result, out, indent=2)
    print("VISION_KEYBOARD", json.dumps(result), flush=True)
    assert result["contacts"][0] and seen_samples and crossed, "Vision keyboard rally did not return across center"
