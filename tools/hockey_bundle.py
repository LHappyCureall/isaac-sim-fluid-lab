"""Public source and aggregate-only allowlist for the interactive air-hockey example."""
import hashlib
import json


GAME = "projects/franka_air_hockey/"
FILES = ("play_hockey.py", "hockey_match.py", "hockey_camera.py", "hockey_track_fit.py", "hockey_vision.py",
         "hockey_learning.py", "hockey_tactics.py", "hockey_guard.py", "panda_ik.py", "prepare_hockey_robot.py",
         "train_hockey_vision.py", "train_hockey_tactics.py", "train_hockey_serve.py", "check_hockey_match.py",
         "check_hockey_vision_ui.py", "check_hockey_rails.py", "hockey_recovery.py", "check_hockey_recovery.py",
         "test_hockey_track_fit.py", "test_hockey_learning.py", "hockey_fast_defense.py", "check_hockey_fast_defense.py",
         "hockey_vision_policy.json", "hockey_point_policy.json", "hockey_serve_policy.json")
RESULT = "results/hockey_tactics_20261201.json"
RAIL_RESULT = "results/hockey_rail_defense_20261201.json"
REAR_RESULT = "results/hockey_rear_rescue_20261201.json"
PREVIEW = "docs/images/franka_air_hockey_player.png"
REVIEWED = {
    "results/hockey_fast_defense_20261202.json": "14ab9ced8f116b7feff271e090ba37b2c35ed10d2be3790352ce9d2f70323abe",
    REAR_RESULT: "3434aa25ce92de9693a3879aa79957015e6e02d9e43221b3cf7e645cd8412262",
    RAIL_RESULT: "1a9fb0817480f96d0ae6e8c09999999f048aa1f0d42ecf505860042e6be38792",
    RESULT: "aa736eff711c3858c3be00c76d97239e1a35ade2afa8e4f303e4f0654a45cce9",
    PREVIEW: "ad032f8e1c33572ae0f2918e713dce4737ae739ddaac15a66c074ecdab740b4f",
}


def prepare(workspace):
    mapping = {GAME+n: GAME+n for n in FILES}
    for n in ("play_franka_air_hockey.bat","play_franka_air_hockey_vision.bat"):
        launcher = "training_lab/air_hockey/" + n
        mapping[launcher] = launcher
    mapping["droplet_out/franka_air_hockey/tactics_20261201/public_summary.json"]=RESULT
    mapping["droplet_out/franka_air_hockey/rail_defense_001/public_summary.json"]=RAIL_RESULT
    mapping["droplet_out/franka_air_hockey/rear_save_001/public_summary.json"]=REAR_RESULT
    mapping["droplet_out/franka_air_hockey/fast_defense_001/assessment.json"]="results/hockey_fast_defense_20261202.json"
    mapping["droplet_out/franka_air_hockey/player_controls_001/installed_vision_left.png"] = PREVIEW
    output=[]
    for source, target in mapping.items():
        data=(workspace/source).read_bytes()
        if not target.endswith(".png"):
            content = data.decode("utf-8-sig").replace("\r\n", "\n")
            if target.endswith((".py", ".bat")):
                content = content.rstrip("\n") + "\n"
            data = content.encode("utf8")
        if target in REVIEWED and hashlib.sha256(data).hexdigest() != REVIEWED[target]:
            raise ValueError(f"Review the changed public experiment artifact before syncing: {target}")
        output.append((target,data))
    return output


def check(root):
    import sys
    import unittest
    for name in FILES:
        path=root/GAME/name
        assert path.is_file(), name
        if path.suffix==".py":
            compile(path.read_text("utf8"),str(path),"exec")
    data=json.loads((root/RESULT).read_text("utf8"))
    fast=json.loads((root/"results/hockey_fast_defense_20261202.json").read_text("utf8"))
    assert fast["eligible"] and fast["test_pass"] and fast["validation_pass"]
    assert all(fast[role]["all"]["n"]==54 for role in ("candidate","baseline"))
    code=(root/GAME/"hockey_fast_defense.py").read_text("utf8").encode()
    assert fast["candidate_sha256"] in {hashlib.sha256(b).hexdigest() for b in (code,code.replace(b"\n",b"\r\n"))}
    for study, split_counts in (("mixed_points", (48,16,24)), ("guarded_serves",(0,24,24))):
        summary=data[study]
        for split,n in zip(("train","validation","test"),split_counts):
            counts=summary.get(split,{})
            assert sum(r["points"] for r in counts.values())==n
            assert all(r["wins"]+r["losses"]+r["dead"]+r["timeouts"]==r["points"] for r in counts.values())
    assert data["opponent"]=="scripted"
    rails=json.loads((root/RAIL_RESULT).read_text("utf8"))
    cases={case[0] for case in rails["conditions"]}
    pairs=rails["pairs"]
    assert len(pairs)==2*len(cases)==16
    assert {(p["case"],p["side"]) for p in pairs}=={(c,s) for c in cases for s in (-1,1)}
    for role, totals in rails["totals"].items():
        assert all(sum(p[role][key] for p in pairs)==value for key,value in totals.items())
    rear = json.loads((root/REAR_RESULT).read_text("utf8"))
    for group in rear["check_by_fixture"].values():
        assert set(group) == {"rest", "rolling", "deep", "fast", "center_control", "rail_control"}
        assert all(row["shots"] == 2 and 0 <= row["own_goal"] <= row["conceded"] <= 2
                   and 0 <= row["returned"] <= 2 and 0 <= row["backward_contact"] <= 2 for row in group.values())
    sys.path.insert(0,str(root/GAME))
    try:
        from hockey_learning import read_profile, BASE
        base=read_profile(root/GAME/"hockey_point_policy.json")
        if not data["mixed_points"]["promoted"]:
            assert all(a==BASE for a in base.values())
        if not data["guarded_serves"]["promoted"]:
            guard=json.loads((root/GAME/"hockey_serve_policy.json").read_text("utf8"))
            assert all(a==BASE for a in guard["defaults"].values())
        suite=unittest.defaultTestLoader.loadTestsFromName("test_hockey_learning")
        assert unittest.TextTestRunner(verbosity=0).run(suite).wasSuccessful()
    finally:
        sys.path.pop(0)
