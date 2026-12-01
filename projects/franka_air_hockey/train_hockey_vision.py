"""Calibrate overhead RGB and select swing lead on independent physical serves."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

LEADS = [.11, .15, .19]
# (x, y, vx, vy), metres and metres/second. Each split has distinct serves.
SHOTS = {
    "train": [
        ("direct", .715, .018, -.44, .020), ("direct", .690, -.086, -.51, .090),
        ("bank", .710, .121, -.43, .37), ("bank", .705, -.144, -.49, -.30)],
    "validation": [
        ("direct", .702, -.041, -.38, -.025), ("direct", .710, .061, -.55, -.11),
        ("bank", .716, -.128, -.44, -.38), ("bank", .701, .155, -.47, .32)],
    "test": [
        ("direct", .705, .024, -.405, -.037), ("direct", .714, -.055, -.515, .028),
        ("direct", .697, .099, -.48, -.103), ("direct", .711, -.095, -.565, .127),
        ("bank", .713, .119, -.415, .36), ("bank", .719, -.146, -.465, -.345),
        ("bank", .699, .142, -.535, .392), ("bank", .716, -.129, -.487, -.404)]}
FIT = [(x,y) for x in (.475,.553,.637,.727) for y in (-.132,0.,.132)]
CAL_CHECK = [(.507,-.071),(.585,.084),(.673,-.103),(.700,.047)]


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calibrate(game, out):
    from hockey_match import position
    from PIL import Image
    groups = []
    game.ready()
    for samples in (FIT,CAL_CHECK):
        group = []
        for x,y in samples:
            game.puck.set_transforms(position(x,y,.1062),game.index)
            game.puck.set_velocities(np.zeros((1,6),np.float32),game.index)
            for _ in range(6):
                game.world.step(render=False)
            pix = game.detector.capture(renders=16)
            truth = game.puck.get_transforms()[0,:2]
            group.append({"xy": truth.tolist(), "pixel": None if pix is None else pix.tolist()})
        groups.append(group)
    fit, check = groups
    save(out/"calibration_observations.json", {"fit":fit, "check":check})
    if any(row["pixel"] is None for row in fit+check):
        raise RuntimeError("Puck not found during static calibration")
    def design(rows):
        return np.array([row["pixel"]+[1.] for row in rows])
    matrix, _, rank, _ = np.linalg.lstsq(design(fit), np.array([r["xy"] for r in fit]), rcond=None)
    errors = np.linalg.norm(design(check)@matrix-np.array([r["xy"] for r in check]),axis=1)
    save(out/"calibration_check.json", {"pixel_to_xy":matrix.tolist(),"rank":int(rank),"check_error_mm":(1000*errors).tolist()})
    Image.fromarray(game.detector.rgb[:,:,:3]).save(out/"overhead_rgb.png")
    if rank!=3 or errors.max()>.005:
        raise RuntimeError("Static camera validation exceeds 5 mm or rank deficient")
    game.matrix = matrix


def run_shot(game, out, stage, role, lead, i, case):
    from hockey_match import position, DT
    kind,x,y,vx,vy=case
    game.oracle = role=="state_reference"
    game.lead=lead
    game.ready()
    game.serve()
    game.puck.set_transforms(position(x,y,.1062),game.index)
    for _ in range(20):
        game.world.step(render=False)
    if not game.oracle:
        game.detector.capture(renders=3)
    initial=game.puck.get_transforms()[0,:3].tolist()
    game.puck.set_velocities(np.array([[vx,vy,0,0,0,0]],np.float32),game.index)
    first_hit=None
    cross=None
    bank=False
    samples=[]
    clock=time.perf_counter()
    for tick in range(480):
        before=game.puck.get_transforms()[0,:3].copy()
        v_before=game.puck.get_velocities()[0,:2].copy()
        game.step()
        if not game.oracle and game.sample_tick==tick:
            samples.append({"tick":tick,"referee_xy":before[:2].tolist(),"rgb_xy":
                None if game.observation is None else game.observation.tolist()})
        after=game.puck.get_transforms()[0,:3]
        v_after=game.puck.get_velocities()[0,:2]
        if first_hit is None and max(abs(before[1]),abs(after[1]))>.194 and v_before[1]*v_after[1]<0:
            bank=True
        if first_hit is None and game.hit_counts[1]:
            first_hit=tick+1
        if (first_hit is not None and before[0]<.565<=after[0] and
            .097<after[2]<.132 and abs(after[1])<.224 and v_after[0]>.05):
            cross=float(after[1])
            break
        if game.phase!="live":
            break
    wall=time.perf_counter()-clock
    row={"split":stage,"role":role,"lead_s":lead,"case_id":i,"intended":kind,"initial_xyz":initial,
         "initial_velocity_xy":[vx,vy],"observed_bank_before_hit":bank,"first_contact_tick":first_hit,
         "returned":cross is not None,"cross_y_m":cross,"end_phase":game.phase,"physics_s":(tick+1)*DT,
         "wall_s":wall,"samples":samples}
    with (out/"shots.jsonl").open("a",encoding="utf8") as f:
        f.write(json.dumps(row,allow_nan=False)+"\n")
    print(stage,role,lead,i,"returned",row["returned"],flush=True)
    return row


def rank(rows, lead):
    successes=[abs(r["cross_y_m"]) for r in rows if r["returned"]]
    return (-len(successes),np.mean(successes) if successes else float("inf"),abs(lead-.15),lead)


def stats(rows):
    errors=[1000*np.linalg.norm(np.array(s["rgb_xy"])-s["referee_xy"]) for r in rows
            for s in r["samples"] if s["rgb_xy"] is not None]
    return {"shots":len(rows),"contacts":sum(r["first_contact_tick"] is not None for r in rows),
            "returns":sum(r["returned"] for r in rows),"direct_returns":sum(r["returned"] for r in rows if r["intended"]=="direct"),
            "bank_returns":sum(r["returned"] for r in rows if r["intended"]=="bank"),
            "observed_banks":sum(r["observed_bank_before_hit"] for r in rows),"detections":len(errors),
            "frames":sum(len(r["samples"]) for r in rows),
            "median_error_mm":float(np.median(errors)) if errors else None,
            "p95_error_mm":float(np.percentile(errors,95)) if errors else None,
            "sim_seconds":sum(r["physics_s"] for r in rows),"wall_seconds":sum(r["wall_s"] for r in rows)}


def experiment(out):
    from hockey_match import Match
    from hockey_vision import VisionMatch
    class Bench(VisionMatch):
        oracle=False
        def _robot_observation(self):
            return Match._robot_observation(self) if self.oracle else super()._robot_observation()
        def _robot(self,obs):
            if self.oracle:
                Match._robot(self,obs)
            else:
                super()._robot(obs)
    game=Bench()
    calibrate(game,out)
    def group(stage,role,lead):
        return [run_shot(game,out,stage,role,lead,i,shot) for i,shot in enumerate(SHOTS[stage],1)]
    training={lead:group("train","rgb",lead) for lead in LEADS}
    finalists=sorted(LEADS,key=lambda l:rank(training[l],l))[:2]
    validation={lead:group("validation","rgb",lead) for lead in finalists}
    lead=min(finalists,key=lambda l:rank(validation[l],l))
    checkpoint=out/"hockey_vision_policy.json"
    save(checkpoint,{"schema":"hockey_rgb_intercept_v1","lead_s":lead,"pixel_to_xy":game.matrix.tolist(),
                     "resolution_hw":[288,480],"control_hz":60,"camera_hz":30,"protocol_sha256":digest(out/"protocol.json")})
    frozen=digest(checkpoint)
    heldout={role:group("test",role,lead if role=="rgb" else .15) for role in ("rgb","state_reference")}
    if frozen!=digest(checkpoint):
        raise RuntimeError("Frozen policy changed during test")
    save(out/"summary.json",{"selected_lead_s":lead,"checkpoint_sha256":frozen,
         "training":{l:stats(v) for l,v in training.items()},"validation":{l:stats(v) for l,v in validation.items()},
         "test":{k:stats(v) for k,v in heldout.items()}})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    out=parser.parse_args().out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    sources=["train_hockey_vision.py","hockey_vision.py","hockey_track_fit.py","hockey_camera.py","hockey_match.py","panda_ik.py"]
    save(out/"protocol.json",{"shots":SHOTS,"leads_s":LEADS,"fit":FIT,"calibration_check":CAL_CHECK,
         "sources_sha256":{s:digest(Path(__file__).with_name(s)) for s in sources},
         "selection":"max actual returns; then smallest mean absolute crossing y among returns; then nearest 0.15 s; then lowest lead",
         "pass":"physical robot contact followed by outgoing crossing at x=0.565 m inside rink within 480 ticks",
         "test":"one paired evaluation for RGB and original state-based controller per serve, no reselection",
         "physics_hz":240,"sim_camera_hz":30,"sim_control_hz":60,"renderer":"RayTracedLighting",
         "render_sync":{"waitIdle":True,"checkForHydraRenderComplete":1000}})
    from isaacsim import SimulationApp
    app=SimulationApp({"headless":True,"width":640,"height":360,"renderer":"RayTracedLighting","extra_args":[
        "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
        "--/exts/isaacsim.core.simulation_manager/default_engine=physx","--/app/asyncRendering=false",
        "--/app/hydraEngine/waitIdle=true","--/app/updateOrder/checkForHydraRenderComplete=1000"]})
    try:
        experiment(out)
    except Exception:
        import traceback
        save(out/"failure.json",{"error":traceback.format_exc()})
        traceback.print_exc()
        app.close(skip_cleanup=False)
        raise
    app.close()
