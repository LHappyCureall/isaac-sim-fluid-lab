"""Acceptance checks for a live two-paddle match; run via play_hockey.py --test."""
import json
from pathlib import Path
import time
import numpy as np
from hockey_match import DT, HEIGHT, PLAYER_MIN, PLAYER_MAX, PLAYER_HOME, ROBOT_PUCK_HOME, position


def acceptance(game, controls, dest, clock_type):
    result = {}
    game.restart()
    game.serve()
    events = []
    robot_returns = []
    last_striker = None
    previous = [0, 0]
    # A scripted player uses the same two movement axes as the keyboard.
    # Move in to serve, recover, then intercept the returning puck.
    for step in range(1200):
        px = game.player_xy[0]
        disk = game.puck.get_transforms()[0]
        vx = game.puck.get_velocities()[0, 0]
        forwards = 1 if game.hit_counts[0] == 0 or (vx > .03 and disk[0] > .625) else -1 if px < .799 else 0
        side = np.sign(disk[1]-game.player_xy[1]) if abs(disk[1]-game.player_xy[1]) > .004 else 0
        before_x = float(disk[0])
        game.step(forwards,side)
        for i in range(2):
            if game.hit_counts[i] > previous[i]:
                last_striker = i
                events.append({"step":step+1,"side":("player","Franka")[i],
                               "puck_vx":float(game.puck.get_velocities()[0,0])})
        previous = game.hit_counts.copy()
        # A deflection can need multiple contact steps before crossing midfield.
        if last_striker == 1 and before_x < .565 <= game.puck.get_transforms()[0, 0]:
            robot_returns.append(step + 1)
            last_striker = None
        if game.phase != "live" or len(robot_returns) == 2:
            break
    result["rally"] = {"contacts":events, "robot_return_crossings":robot_returns,
                       "end_phase":game.phase, "ticks":game.round_steps}
    print("RALLY",result["rally"], flush=True)
    sides = [e["side"] for e in events]
    assert sides[:4]==["player","Franka","player","Franka"], "Expected two robot returns in a single rally"
    assert len(robot_returns) == 2, "Two Franka returns must physically cross midfield"
    game.faceoff()
    game.serve()
    # Exercise player bounds and a real side-wall bounce.
    for _ in range(180):
        game.step(-1,1)
    physical_xy = game.player.get_transforms()[0,:2]
    assert np.allclose(physical_xy,PLAYER_MAX,atol=.001)
    result["human_limits_xy_m"] = physical_xy.tolist()
    game.puck.set_transforms(position(.64,.152,.1062),game.index)
    game.puck.set_velocities(np.array([[0,.43,0,0,0,0]],np.float32),game.index)
    bounce = False
    for _ in range(130):
        game.step()
        if game.puck.get_velocities()[0,1] < -.03:
            bounce = True
            break
    assert bounce and game.phase=="live"
    result["side_rail_bounced"] = True
    game.pause()
    stopped = game.puck.get_transforms().copy()
    ticks = game.ticks
    for _ in range(30):
        game.step(1,1)
    assert game.ticks==ticks and np.array_equal(stopped,game.puck.get_transforms())
    game.pause()
    game.step()
    assert game.ticks==ticks+1
    result["pause_resume"] = True

    # Short approach fixtures verify both score lines, frozen scoring and re-serve.
    game.restart()
    servers = []
    for x, vx, score, due in [(.247,-.35,[1,0],"Franka"), (.247,-.35,[2,0],"Franka"),
                              (.832,.35,[2,1],"player")]:
        game.serve()
        game.puck.set_transforms(position(x, .078, .1062),game.index)
        game.puck.set_velocities(np.array([[vx,0,0,0,0,0]],np.float32),game.index)
        for _ in range(110):
            game.step()
        assert game.phase=="goal" and game.scores==score,(game.phase,game.scores,score)
        assert game.next_server == due
        servers.append(due)
        if due == "Franka":
            game.serve()
            assert game.server == due and np.allclose(game.puck.get_transforms()[0,:3], ROBOT_PUCK_HOME)
            for _ in range(360):
                game.step()
                if game.hit_counts[1] and game.puck.get_transforms()[0,0] > .565:
                    break
            assert game.hit_counts[1] and game.puck.get_transforms()[0,0] > .565
    result["servers_after_consecutive_goals"] = servers
    result["successive_goal_fixture_scores"] = game.scores.copy()
    # Each placement is followed by a real PhysX step. A short, playable hop
    # and a shot passing over an end rail must have different outcomes.
    game.serve()
    game.puck.set_transforms(position(.65, 0., .1062), game.index)
    game.puck.set_velocities(np.array([[0.,0.,.35,0.,0.,0.]], np.float32), game.index)
    for _ in range(24):
        game.step()
    assert game.phase == "live" and game.scores == score
    result["short_hop_in_play"] = True
    exits = {}
    for name, xyz, velocity in (
        ("airborne", (.65, 0., .1062), (0., 0., 1.5)),
        ("wide_end", (.850, .15, .152), (1., 0., 0.)),
        ("behind_goal", (.895, 0., .1062), (0., 0., 0.)),
        ("sideline", (.66, -.255, .147), (0., -.25, 0.)),
        ("below_deck", (.65, 0., .02), (0., 0., 0.)),
    ):
        game.faceoff()
        game.serve()
        game.puck.set_transforms(position(*xyz), game.index)
        game.puck.set_velocities(np.array([[*velocity, 0., 0., 0.]], np.float32), game.index)
        for _ in range(60):
            game.step()
            if game.phase != "live":
                break
        assert game.phase == "dead" and game.scores == score, (name, game.phase, game.scores)
        exits[name] = game.dead_reason
    result["dead_ball_fixtures"] = exits
    game.serve()
    assert game.phase=="live" and game.scores==score and game.hit_counts==[0,0]
    game.restart()
    assert game.phase=="ready" and game.scores==[0,0]
    if controls:
        import carb.input
        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
        provider = carb.input.acquire_input_provider()
        keys = carb.input.KeyboardInput
        types = carb.input.KeyboardEventType
        def key(k, pressed):
            provider.buffer_keyboard_key_event(controls.keyboard,types.KEY_PRESS if pressed else types.KEY_RELEASE,k,0)
            game.world.render()
            controls.dispatch()
        def tap(k):
            key(k, True)
            key(k, False)
        tap(keys.ENTER)
        assert game.phase=="live"
        for k, expected in ((keys.D,(0,1)),(keys.LEFT,(0,-1)),(keys.W,(1,0)),(keys.DOWN,(-1,0))):
            key(k, True)
            assert controls.axes()==expected,(str(k), controls.axes())
            before=game.player.get_transforms()[0,:2].copy()
            for _ in range(12):game.step(*controls.axes())
            key(k, False)
            assert controls.axes()==(0,0)
            after=game.player.get_transforms()[0,:2].copy()
            assert np.linalg.norm(after-before)>.0001
            for _ in range(40):game.step()
        tap(keys.P)
        assert game.phase=="paused"
        tap(keys.P)
        assert game.phase=="live"
        tap(keys.R)
        assert game.phase=="ready"
        tap(keys.N)
        assert game.scores==[0,0] and controls.window.visible
        result["native_ui_inputs"] = ["ENTER","W","D","LEFT","DOWN","P","R","N"]
        viewport = get_active_viewport()
        assert str(viewport.camera_path)=="/World/PlayerCamera"
        clock = clock_type()
        tap(keys.ENTER)
        key(keys.W, True)
        start = time.perf_counter()
        frames = 0
        while time.perf_counter()-start < 2.:
            if game.hit_counts[0] and controls.axes()[0]:
                key(keys.W, False)
            clock.frame(game, controls)
            frames += 1
            if game.hit_counts[1]:
                break
        key(keys.W, False)
        wall = time.perf_counter()-start
        assert min(game.hit_counts)>0,(game.hit_counts, game.phase, frames, wall)
        result["windowed_keyboard_rally"] = {"physics_s":game.round_steps*DT,"wall_s":wall,"display_frames":frames,"contacts":game.hit_counts.copy()}
        tap(keys.P)
        frozen=game.puck.get_transforms().copy()
        for _ in range(4):clock.frame(game,controls)
        assert np.array_equal(frozen,game.puck.get_transforms())
        tap(keys.N)
        # Native Stop invalidates the old views; normal application loop recovers.
        game.world.stop()
        clock.frame(game,controls)
        assert game.phase=="ready" and game.world.is_playing()
        tap(keys.ENTER)
        for _ in range(4): clock.frame(game,controls)
        assert game.ticks>0
        tap(keys.N)
        result["native_stop_recovery"]=True
        # Capture the actual player view once lighting and materials have settled.
        if dest:
            image = dest.with_suffix(".png")
            if image.exists():raise FileExistsError(image)
            for _ in range(30):game.world.render()
            capture = capture_viewport_to_file(viewport,str(image.resolve()))
            deadline = time.monotonic()+15
            while (not image.exists() or image.stat().st_size<1000) and time.monotonic()<deadline:
                game.world.render()
            assert image.stat().st_size>1000
            result["viewport_capture"]=image.name
    if dest:
        with dest.open("x",encoding="utf8") as f:
            json.dump(result,f,indent=2,allow_nan=False)
    print("MATCH_ACCEPTANCE",json.dumps(result),flush=True)
