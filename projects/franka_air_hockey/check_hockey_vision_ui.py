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
    assert lateral["short_A"] < -.025
    for direction, sign, label in ((3, 1, "button_D"), (2, -1, "button_A")):
        before = side_m()
        controls.move_buttons[direction].call_clicked_fn()
        advance(clock, 80)
        lateral[label] = side_m() - before
        assert sign*lateral[label] > .025, lateral

    game.restart()
    tap(kb.ENTER)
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
    from hockey_match import position, PUCK_HOME
    with tempfile.TemporaryDirectory(dir=dest.parent if dest else None) as temp:
        game.configure(game.defaults, temp)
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
        tap(kb.R)
        tap(kb.ENTER)
        # Independent scoring fixture; no strategy is credited for this own goal.
        game.puck.set_transforms(position(.240, .04, .1062), game.index)
        game.puck.set_velocities(np.array([[-.45,0,0,0,0,0]],np.float32),game.index)
        for _ in range(40):
            game.step()
            if not game.point_open:
                break
        assert game.last_point["outcome"] == "loss" and game.last_point["action"] is None
        tap(kb.ENTER)
        tap(kb.P)
        tap(kb.R)
        # Reproduce a flyout mid-point after a tactic was selected. Journal
        # it exactly once, then recover through the ordinary interactive loop.
        tap(kb.F)
        for _ in range(220):
            game.step()
            if game.action is not None:
                break
        assert game.action is not None and game.point_open
        score_before = game.scores.copy()
        counted_before = sum(n for wins, n in game.learner.counts.values())
        number_before = game.point_number
        game.puck.set_transforms(position(.65,0.,.1062),game.index)
        game.puck.set_velocities(np.array([[0.,0.,1.5,0.,0.,0.]],np.float32),game.index)
        for _ in range(60):
            game.step()
            if game.phase == "dead":
                break
        assert game.phase == "dead" and game.last_point["dead_reason"] == "Puck flew off the rink"
        clock.frame(game,controls)
        assert game.phase == "live" and game.server == "player" and game.point_number == number_before + 1
        assert game.scores == score_before and sum(n for wins, n in game.learner.counts.values()) == counted_before
        assert np.allclose(game.puck.get_transforms()[0,:3], PUCK_HOME, atol=.0001)
        assert np.allclose(game.puck.get_velocities(), 0., atol=.0001) and not game.seen
        key(kb.W, True)
        try:
            for _ in range(60):
                clock.frame(game,controls)
                if game.hit_counts[0]:
                    break
            assert game.hit_counts[0] and game.point_number == number_before + 1
        finally:
            key(kb.W, False)
        tap(kb.R)
        result["flyout_auto_reserve"] = {"score_before":score_before, "score_after":game.scores.copy(),
                                          "learning_count_delta":0,"fresh_player_hit":True}
        log = game.journal.path
        game.close_recording()
        points = [json.loads(line) for line in (log/"points.jsonl").read_text().splitlines()]
        events = [json.loads(line) for line in (log/"events.jsonl").read_text().splitlines()]
        assert len(points)==5 and len({r["point"] for r in points})==5
        assert [r["outcome"] for r in points[2:]] == ["aborted", "dead", "aborted"]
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
