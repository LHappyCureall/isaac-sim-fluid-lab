"""Explicit publication list for the 29–30 November GUI and dispensing studies."""
import hashlib
import json
from pathlib import Path


DUAL = "projects/pour_policy_dual_cup/"
LINE = "projects/pour_policy_conveyor/"
GUI = "droplet_out/robot_target_volume_40ml/gui_validation_20261129_001/"
CASES = GUI + "cases_002/"
CUPS = "droplet_out/pour_policy_dual_cup/round_001/"
RUNS = "droplet_out/pour_policy_conveyor/"
RESULT = "results/dispensing_20261130/"
MANIFEST = "tools/dispensing_20261130_manifest.json"
GUI_ARCHIVE = "research/gui40_20261129/"
PYTHON = {
    **{DUAL + n: DUAL + n for n in ("train_split.py", "split_motion.py", "dual_liquid.py",
                                      "review_split.py", "plot_split.py")},
    **{LINE + n: LINE + n for n in ("train_line.py", "train_conveyor.py", "line_motion.py",
        "line_liquid.py", "continuous_carrier.py", "usd_support.py", "review_line.py",
        "make_line_scene.py", "refill_line.py", "continuous_feed.py")},
    CASES + "source_snapshot/robot_target_volume_40ml.py": GUI_ARCHIVE + "robot_target_volume_40ml.py",
    CASES + "source_snapshot/live_session.py": GUI_ARCHIVE + "projects/pour_policy_upstream40_gui/live_session.py",
}
RESULT_FILES = {
    CUPS + "paired_results.json": RESULT + "dual_cup.json",
    CUPS + "two_cup_results.png": "docs/images/dual_cup_20261130.png",
    RUNS + "line_001/verified_results.json": RESULT + "indexed.json",
    RUNS + "continuous_001/verified_results.json": RESULT + "continuous.json",
    RUNS + "continuous_001/frozen_policy.json": RESULT + "continuous_policy.json",
}
GUI_VALID = CASES + "validation.json"
GUI_AUDIT = GUI + "independent_visible_audit.json"
REFILL = RUNS + "refill_001/summary.json"
FEED = RUNS + "feed_001/summary.json"
EXTRA_INPUTS = (GUI_VALID, GUI_AUDIT, REFILL, FEED, REFILL.replace("summary", "protocol"), FEED.replace("summary", "protocol"))


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def encoded(data):
    return (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Unexpected publication anchor: " + old)
    return text.replace(old, new)


def public_python(name, data):
    src = data.decode("utf-8-sig").replace("\r\n", "\n")
    if name.startswith(CASES):
        # Kit Script Editor executes a temp file; require the actual project root.
        pattern = 'os.environ.get("ISAAC_FLUID_PROJECT_ROOT", r"C:' + chr(92) + 'omninverse")'
        src = replace_once(src, pattern, 'os.environ["ISAAC_FLUID_PROJECT_ROOT"]')
    elif name == LINE + "make_line_scene.py":
        src = replace_once(src, "    handles = bootstrap(ROOT)", """    sys.path.insert(0, str(ROOT))
    from lab_paths import require_isaac_sim_root
    sdk = require_isaac_sim_root()
    handles = bootstrap(sdk)""")
        for ext in ("extscache", "exts/omni.pip.compute/pip_prebundle"):
            src = replace_once(src, 'ROOT/"' + ext + '"', 'sdk/"' + ext + '"')
    elif name == LINE + "continuous_feed.py":
        src = replace_once(src, "import gzip\n", "import gzip\nimport hashlib\n")
        src = replace_once(src, "source_sha=str(Path(__file__).resolve())",
                          "source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()")
    compile(src, name, "exec")
    return src.rstrip().encode() + b"\n"


def gui_result(data):
    audit = json.loads(data[GUI_AUDIT])
    validation = json.loads(data[GUI_VALID])
    if not (audit["complete"] and audit["pass"] and validation["all_task_cases_passed"]
            and audit["validation_report_sha256"] == digest(data[GUI_VALID])):
        raise ValueError("40 mL visible audit or validation binding differs")
    for name in ("robot_target_volume_40ml.py", "live_session.py"):
        if audit["sources"][name]["sha256"] != digest(data[CASES + "source_snapshot/" + name]):
            raise ValueError("GUI source differs from its audited snapshot")
    fields = ("seed", "label", "received_ml", "error_ml", "action_duration_s",
              "post_completed_steps", "peak_all_label_spilled_particles", "visible_wall_elapsed_s")
    return dict(date="2026-11-29", scope="visible integration, including same-seed pause/resume",
                completed_cases=audit["completed_visible_cases"], unique_seeds=audit["unique_visible_seeds"],
                partial_attempts=audit["all_nonempty_physical_attempts"] - audit["completed_visible_cases"],
                cases=[{k: r[k] for k in fields} for r in validation["results"]])


def refill_result(data, name):
    summary = json.loads(data[name])
    if not summary["complete"]:
        raise ValueError("Incomplete refill study")
    rows = []
    for r in summary["episodes"]:
        refills = r["refills"] if name == FEED else [r["refill"]]
        rows.append(dict(seed=r["seed"], doses_ml=r["doses_ml"], passed=r["passed"],
                         peak_spill_particles=r["peak_spill"], bypass_peak_particles=r["gap_peak"],
                         after_dispatch_change_particles=r["after_dispatch_change_particles"],
                         refills=[{k: item[k] for k in ("tube_before_ml", "tube_after_ml", "added_ml")}
                                  for item in refills]))
    protocol = json.loads(data[name.replace("summary", "protocol")])
    source = LINE + ("continuous_feed.py" if name == FEED else "refill_line.py")
    recorded = protocol.get("source_sha")
    recorded_digest = recorded if isinstance(recorded, str) and len(recorded) == 64 and all(
        c in "0123456789abcdef" for c in recorded) else None
    provenance = {"recorded_entry_sha256": recorded_digest, "current_workspace_entry_sha256": digest(data[source]),
                  "matches_recorded_entry": (recorded_digest == digest(data[source])) if recorded_digest else None}
    return dict(date="2026-11-30", scope="engineering extension with a prescribed particle inlet", provenance=provenance,
                cup_target_ml=10, tolerance_ml=.5, passed=summary["passed"], trials=rows)


# Active station/variable inputs grew a per-cup radius and a different tilt schedule.
# Keep the byte-verified November experiment in its original module namespace.
DECEMBER_VARIANTS = {
    LINE + "line_motion.py": "af7da0f00a45d7b7794e155558dd9539eb0980725e69985ca4eb7e33b59ebeb6",
    LINE + "line_liquid.py": "0b5d1a0a050cf59ed899f2ed9fe9c7c0747412c9efd26c78cf4b72b254e4a900",
}


def collect(root):
    inputs = {}
    for name in (*PYTHON, *RESULT_FILES, *EXTRA_INPUTS):
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Outside publication source root: " + name)
        raw = path.read_bytes()
        if name in DECEMBER_VARIANTS and digest(raw) == DECEMBER_VARIANTS[name]:
            snapshot = (root / LINE / "archives/20261130" / path.name).resolve()
            if not snapshot.is_relative_to(root):
                raise ValueError("Outside publication source root: " + name)
            raw = snapshot.read_bytes()
        inputs[name] = raw
    output = {dest: public_python(name, inputs[name]) for name, dest in PYTHON.items()}
    for name, dest in RESULT_FILES.items():
        output[dest] = encoded(json.loads(inputs[name])) if dest.endswith(".json") else inputs[name]
    output[RESULT + "gui40.json"] = encoded(gui_result(inputs))
    for name, slug in ((REFILL, "refill"), (FEED, "feed")):
        output[RESULT + slug + ".json"] = encoded(refill_result(inputs, name))
    return inputs, output


def prepare(root, project):
    manifest = json.loads((project / MANIFEST).read_text(encoding="utf8"))
    inputs, output = collect(root.resolve())
    for group, files in (("inputs", inputs), ("published", output)):
        if manifest[group] != {name: digest(raw) for name, raw in files.items()}:
            raise ValueError("Reviewed dispensing " + group + " changed; inspect the source before syncing")
    return list(output.items())


def check(project):
    manifest = json.loads((project / MANIFEST).read_text(encoding="utf8"))
    expected = {*PYTHON.values(), *RESULT_FILES.values(), *(RESULT + n + ".json" for n in ("refill","feed","gui40"))}
    if set(manifest["published"]) != expected or set(manifest["inputs"]) != set((*PYTHON,*RESULT_FILES,*EXTRA_INPUTS)):
        raise ValueError("Incomplete dispensing publication list")
    for name, sha in manifest["published"].items():
        data = (project / name).read_bytes()
        if name.endswith((".py", ".json")):
            data = data.replace(b"\r\n", b"\n")
        if digest(data) != sha:
            raise ValueError("Published dispensing file differs: " + name)
        if name.endswith(".py"):
            compile(data, name, "exec")
