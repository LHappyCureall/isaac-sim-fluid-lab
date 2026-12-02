"""Allowlisted variable-size empty-cup trainer and its frozen public exam summary."""
import hashlib
import json

LAB = "training_lab/cup_handling/"
COURSE = LAB+"vision_training/"
MODEL = COURSE+"models/random_orders_champion_20261202.json"
BASE = COURSE+"models/regrasp_candidate_20261202.json"
RESULT = "results/franka_random_cups_20261202.json"
PUBLIC = (LAB+"train_random_cups.bat", *(COURSE+n for n in
    ("RANDOM_CUPS.md","random_orders.py","random_cup_cell.py","random_cups_demo.py","train_random_cups.py","review_random_cups.py")))


def prepare(workspace):
    pairs = [(n,(workspace/n).read_bytes()) for n in PUBLIC]
    root = workspace/"training_lab/runs/cup_handling/random_orders"
    source = json.loads((root/"exam_975000000000/reviewed.json").read_text("utf8"))
    assert source["protocol"]=="random_empty_cups_v1" and len(source["rounds"])==4
    champ = source["champion"]
    assert champ=="three_cup_champion" or champ in {r["run"] for r in source["rounds"] if r["promoted"]}
    checkpoint = workspace/BASE if champ=="three_cup_champion" else root/champ/"candidate.json"
    raw = checkpoint.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==source["champion_sha"]
    published = dict(source)
    failures = published.pop("failures")
    published["failed_exam_orders"] = len(failures)
    published["checkpoint_file"] = BASE if champ=="three_cup_champion" else MODEL
    if champ!="three_cup_champion":
        pairs.append((MODEL,raw))
    pairs.append((RESULT,(json.dumps(published,indent=2,allow_nan=False)+"\n").encode()))
    from edge_release_bundle import prepare as prepare_edge_study
    pairs.extend(prepare_edge_study(workspace))
    return pairs


def check(repo):
    for name in PUBLIC:
        p = repo/name
        assert p.is_file(), name
        if p.suffix==".py":
            compile(p.read_text("utf8"),name,"exec")
    data = json.loads((repo/RESULT).read_text("utf8"))
    assert data["protocol"]=="random_empty_cups_v1" and len(data["rounds"])==4
    exam = data["exam"]
    assert exam["orders"]==15 and exam["requested"]==45
    assert data["failed_exam_orders"]==exam["orders"]-exam["passed"]
    assert sum(data["layouts"].values())==15
    by_size = data["exam_by_cup_count"]
    assert set(by_size)==set("12345")
    assert all(v["orders"]==3 and v["requested"]==3*int(k) for k,v in by_size.items())
    assert all(sum(v[k] for v in by_size.values())==exam[k] for k in ("orders","requested","placed","passed","tipped"))
    champion = "three_cup_champion"
    samples = 0
    for r in data["rounds"]:
        assert r["parent"]==champion and r["train"]["requested"]==30 and r["train"]["orders"]==10
        samples += r["new_samples"]
        assert r["cumulative_samples"]==samples
        checks = []
        for s in ("validation","test"):
            a,b = r[s]["candidate"],r[s]["parent"]
            assert a["requested"]==b["requested"]==15 and a["orders"]==b["orders"]==5
            checks.append(a["passed"]>=b["passed"] and a["tipped"]<=b["tipped"] and a["placed"]>=b["placed"]
                          and (a["passed"]>b["passed"] or a["tipped"]<b["tipped"]))
        assert r["promoted"]==all(checks)
        if all(checks):
            champion = r["run"]
    assert data["champion"]==champion
    assert data["checkpoint_file"]==(BASE if champion=="three_cup_champion" else MODEL)
    model = (repo/data["checkpoint_file"]).read_bytes().replace(b"\r\n",b"\n")
    assert data["champion_sha"] in {hashlib.sha256(v).hexdigest() for v in (model,model.replace(b"\n",b"\r\n"))}
    from edge_release_bundle import check as check_edge_study
    check_edge_study(repo)
