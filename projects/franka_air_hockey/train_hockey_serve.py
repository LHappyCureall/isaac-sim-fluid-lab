"""Independent, paired serve-to-goal study with a visible moving goalkeeper."""
import argparse
import random
import traceback
from pathlib import Path

from hockey_learning import BASE, CONTEXTS, read_profile
from train_hockey_tactics import fixtures, performance, run_case, save, sha, summarize


def serve_fixtures(seed, n):
    cases=fixtures(seed,n)
    rng=random.Random(seed+9)
    for i,c in enumerate(cases):
        c["kind"]="serve"
        c["guard_y"]=(-1 if i%2==0 else 1)*rng.uniform(.028,.090)
    return cases


def run(out, sets):
    from hockey_guard import GuardMatch, GUARDS
    root=Path(__file__).parent
    base=read_profile(root/"hockey_point_policy.json")
    profiles={"baseline":dict.fromkeys(GUARDS,BASE),
              "away_normal":dict(zip(GUARDS,["right_normal","left_normal"])),
              "away_fast":dict(zip(GUARDS,["right_fast","left_fast"]))}
    game=GuardMatch.from_checkpoint(root/"hockey_vision_policy.json")
    def group(split, role):
        return [run_case(game,out,split,role,base|profiles[role],c) for c in sets[split]]
    val={role:group("validation",role) for role in profiles}
    candidate=max(("away_normal","away_fast"),key=lambda role:performance(val[role]))
    preferred=candidate if performance(val[candidate])>performance(val["baseline"]) else "baseline"
    save(out/"frozen.json",{"selected_away":candidate,"validation_choice":preferred,"profiles":profiles,
                            "protocol_sha256":sha(out/"protocol.json")})
    fingerprint=sha(out/"frozen.json")
    test={role:group("test",role) for role in ("baseline",candidate)}
    assert fingerprint==sha(out/"frozen.json")
    c,b=summarize(test[candidate]),summarize(test["baseline"])
    promoted=preferred==candidate and c["wins"]>b["wins"] and c["losses"]<=b["losses"] and c["returns"]>=b["returns"]
    save(out/"summary.json",{"schema":1,"opponent":"scripted","selected_away":candidate,"validation_choice":preferred,
         "promoted":promoted,"frozen_sha256":fingerprint,"validation":{k:summarize(v) for k,v in val.items()},
         "test":{k:summarize(v) for k,v in test.items()},
         "classified_heldout_first_swing":{k:sum(r["context"] in GUARDS for r in v) for k,v in test.items()}})
    save(out/"hockey_serve_policy.json",{"schema":"hockey_goalie_serve_v1","defaults":profiles[candidate if promoted else "baseline"],
         "promoted":promoted,"study_protocol_sha256":sha(out/"protocol.json")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    out=p.parse_args().out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    sets={"validation":serve_fixtures(781101,8),"test":serve_fixtures(781102,12)}
    root=Path(__file__).parent
    save(out/"protocol.json",{"fixtures":sets,"seeds":[781101,781102],"point_cap_s":3,
         "condition":"robot serve with stationary puck, defender initially +/-28 to 90 mm, live tracking defender",
         "selection":"validation net goals, wins, returns; baseline wins ties; freeze before test",
         "release":"validation chooses away, test wins improve and losses/returns do not regress",
         "sources_sha256":{n:sha(root/n) for n in ("train_hockey_serve.py","train_hockey_tactics.py","hockey_guard.py","hockey_learning.py",
         "hockey_tactics.py","hockey_vision.py","hockey_camera.py","hockey_match.py","panda_ik.py","hockey_point_policy.json","hockey_track_fit.py","hockey_vision_policy.json")}})
    from isaacsim import SimulationApp
    app=SimulationApp({"headless":True,"width":640,"height":360,"renderer":"RayTracedLighting","extra_args":[
        "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
        "--/exts/isaacsim.core.simulation_manager/default_engine=physx","--/app/asyncRendering=false",
        "--/app/hydraEngine/waitIdle=true","--/app/updateOrder/checkForHydraRenderComplete=1000"]})
    status=0
    try:
        run(out,sets)
    except Exception:
        traceback.print_exc()
        status=1
    finally:
        app.close(exit_code=status)
