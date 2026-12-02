"""Publish the camera-clear cup study and verified aggregates, never the order journals."""
import hashlib
import json

COURSE="training_lab/cup_handling/vision_training/"
STUDY="training_lab/runs/cup_handling/edge_recovery/"
FILES=("edge_diagnose.py","edge_policy.py","edge_trials.py","edge_review.py",
       "edge_match.py","edge_match_review.py","EDGE_RECOVERY.md")
SUMMARY="results/franka_edge_cups_20261202.json"
FIGURE="docs/images/franka_cup_edge_diagnosis.png"
POLICY=COURSE+"models/edge_recovery_champion.json"


def prepare(workspace):
    root=workspace/STUDY
    study=json.loads((root/"study_982430000000/reviewed.json").read_text("utf8"))
    match=json.loads((root/"incumbent_match_001/reviewed.json").read_text("utf8"))
    deployment=json.loads((root/"incumbent_match_001/deployment.json").read_text("utf8"))
    assert study["model_sha"]==match["candidate_sha"]==deployment["candidate_sha"]
    assert not deployment["deployed"] or match["eligible"]
    files=[(COURSE+n,(workspace/COURSE/n).read_bytes()) for n in FILES]
    files.append((FIGURE,(root/"diagnosis_001/edge_diagnosis.png").read_bytes()))
    summary=dict(protocol="edge_recovery_incumbent_comparison_v1",calibration_study=study,
                 incumbent_match=match,decision=deployment)
    files.append((SUMMARY,(json.dumps(summary,indent=2,allow_nan=False)+"\n").encode()))
    if deployment["deployed"]:
        raw=(workspace/POLICY).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==match["candidate_sha"]
        files.extend(((POLICY,raw),(COURSE+"run_promoted_cups.py",(workspace/COURSE/"run_promoted_cups.py").read_bytes())))
    return files


def check(repo):
    for n in FILES:
        assert (repo/COURSE/n).is_file()
    assert (repo/FIGURE).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    report=json.loads((repo/SUMMARY).read_text("utf8"))
    d=report["calibration_study"]
    m=report["incumbent_match"]
    assert d["counts"]==dict(calibration=21,replay=1,validation=20,test=30)
    assert d["model_sha"]==m["candidate_sha"] and d["replay_pass"]
    assert sum(v["pass_orders"] for v in m["test_by_count"]["candidate"].values())==m["test"]["candidate"]["pass_orders"]
    for s,n in (("validation",10),("test",20)):
        for role in ("candidate","baseline"):
            a=m[s][role]
            assert a["orders"]==n and a["requested"]==n*3 and 0<=a["placed"]<=n*3
    if report["decision"]["deployed"]:
        assert m["eligible"] and (repo/COURSE/"run_promoted_cups.py").is_file()
        raw=(repo/POLICY).read_bytes().replace(b"\r\n",b"\n")
        assert m["candidate_sha"] in [hashlib.sha256(b).hexdigest() for b in (raw,raw.replace(b"\n",b"\r\n"))]
        assert json.loads(raw)["clear_stock_view"]
