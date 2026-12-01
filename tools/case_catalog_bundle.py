"""Assemble the December inventory from named sources and selected measurements."""
import hashlib
import json
import re
from pathlib import Path

PROJECT = "projects/"
RESULT = "results/case_catalog_20261201/"
MANIFEST = "tools/case_catalog_20261201_manifest.json"
PRECISION = PROJECT + "franka_precision_pilots/"
HOCKEY = PROJECT + "franka_air_hockey/"
REEF = PROJECT + "cable_lay_gully/"
LINE = PROJECT + "pour_policy_conveyor/"
VARIANT = PROJECT + "pour_policy_conveyor_variants/"
IMPACT = PROJECT + "droplet_impact_pilots/"
PRECISION_RUN = "droplet_out/franka_precision_pilots/20261201/"
GAME_RUN = "droplet_out/franka_air_hockey/"
CABLE_RUN = "droplet_out/cable_lay_gully/"
LINE_RUN = "droplet_out/pour_policy_conveyor/"
CODE = {}
for directory, names in (
    (PRECISION, ("franka_precision_pilots.py", "replay_precision_pilots.py", "verify_precision_pilots.py", "edge_calibration.json")),
    (HOCKEY, ("air_hockey.py", "export_hockey.py")),
    (REEF, ("train_random_reefs.py", "train_reef_walk.py", "train_reef_robot.py", "build_random_open.py", "random_reefs_on_open.py")),
    ("", ("robot_target_volume_40ml.py", PROJECT + "pour_policy_upstream40_gui/live_session.py")),
):
    CODE.update({directory + name: directory + name for name in names})
CODE.update({LINE + name: VARIANT + name for name in ("line_motion.py", "line_liquid.py", "station_hold.py", "variable_dose.py")})
CODE.update({name: IMPACT + name for name in ("droplet_splash.py", "droplet_milkcrown.py", "droplet_run.py",
                                            "droplet_milkcrown_newton_play.py", "apply_water_material.py", "robot_preview.py")})
FIGURES = {
    PRECISION_RUN + "diagnostics.png": "docs/images/franka_precision_pilots_20261201.png",
    "droplet_out/table_comparison/table_options_comparison.png": "docs/images/milkcrown_table_options.png",
}

def sha(data):
    return hashlib.sha256(data).hexdigest()

def select(record, fields):
    return {key: record[key] for key in fields.split()}

def encode(data):
    return (json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()

def public_source(name, raw):
    text = raw.decode("utf-8-sig").replace("\r\n", "\n")
    def replace(old, new):
        nonlocal text
        if text.count(old) != 1:
            raise ValueError(f"Review changed source anchor in {name}: {old}")
        text = text.replace(old, new)
    def line(prefix, new):
        matches = [s for s in text.splitlines() if s.startswith(prefix)]
        if len(matches) != 1:
            raise ValueError(f"Review changed line in {name}: {prefix}")
        replace(matches[0], new)
    if name.endswith(("/station_hold.py", "/variable_dose.py")):
        replace("import gzip\n", "import gzip\nimport hashlib\n")
        replace('sys.path.insert(0, str(ROOT))', 'sys.path.insert(0, str(ROOT))\nsys.path.insert(0, str(ROOT / "projects/pour_policy_conveyor"))')
        replace("droplet_out/pour_policy_conveyor/continuous_001/frozen_policy.json", "results/dispensing_20261130/continuous_policy.json")
        replace("source_sha=str(Path(__file__).resolve())", "source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()")
    elif name.endswith("/air_hockey.py"):
        line("ARM_ASSET=", 'ARM_ASSET = Path(os.environ.get("HOCKEY_FRANKA_USD", Path(__file__).resolve().parents[2] / "assets/robot_testtube_pour/franka/panda_arm_hand/panda_arm_hand.usda"))')
    elif name.endswith("/export_hockey.py"):
        line("root=Path(", 'root = Path(__file__).resolve().parents[2]\nsys.path.insert(0, str(root))\nfrom lab_paths import require_isaac_sim_root\nsdk = require_isaac_sim_root()')
        replace('root/"extscache"', 'sdk/"extscache"')
        replace("bootstrap(root)", "bootstrap(sdk)")
        line("    asset=root/", '    asset = Path(os.environ.get("HOCKEY_FRANKA_USD", root / "assets/robot_testtube_pour/franka/panda_arm_hand/panda_arm_hand.usda"))')
    elif name.endswith(("train_reef_robot.py", "build_random_open.py")):
        replace("add_g1.H1_USD", "add_g1.h1_usd()")
        if name.endswith("build_random_open.py"):
            replace('    schema = next((ROOT / "extscache")', '    from lab_paths import require_isaac_sim_root\n    schema = next((require_isaac_sim_root() / "extscache")')
    elif name.endswith("train_reef_walk.py"):
        replace("CROUCH, H1_USD, ROBOT", "CROUCH, h1_usd, ROBOT")
        replace("os.path.relpath(H1_USD,", "os.path.relpath(h1_usd(),")
    elif name == "droplet_run.py":
        line("OUT = os.environ", 'from pathlib import Path\nOUT = os.environ.get("DROPLET_OUT", str(Path(__file__).resolve().parents[2] / "droplet_out/impact_preview"))')
        line("SCRIPT = os.environ", 'SCRIPT = os.environ.get("DROPLET_SCRIPT", str(Path(__file__).with_name("droplet_splash.py")))')
    elif name == "droplet_milkcrown_newton_play.py":
        replace("import importlib.util\n", "import importlib.util\nimport os\nfrom pathlib import Path\n")
        line('    r"', '    Path(os.environ["ISAAC_FLUID_PROJECT_ROOT"]) / "droplet_milkcrown_newton.py",')
    elif name == "apply_water_material.py":
        line("1. Start ", "1. Start Isaac Sim from your installation.")
    elif name == "robot_preview.py":
        line("OUT = ", 'from pathlib import Path\nOUT = str(Path(__file__).resolve().parents[2] / "droplet_out/robots")')
    elif name.endswith(("robot_target_volume_40ml.py", "/live_session.py")):
        text, count = re.subn(r'os\.environ\.get\("ISAAC_FLUID_PROJECT_ROOT", r"[^"]+"\)', 'os.environ["ISAAC_FLUID_PROJECT_ROOT"]', text)
        if count != 1:
            raise ValueError("Review GUI root anchor: " + name)
    text = "\n".join(row.rstrip() for row in text.splitlines()).rstrip() + "\n"
    if name.endswith(".py"):
        compile(text, name, "exec")
    return text.encode()

def collect(workspace):
    from workspace_case_paths import workspace_file

    inputs, output = {}, {}
    def read(name):
        path = workspace_file(workspace, name).resolve()
        if not path.is_relative_to(workspace.resolve()):
            raise ValueError("Source outside workspace: " + name)
        data = path.read_bytes()
        inputs[name] = sha(data)
        return data
    def load(name):
        return json.loads(read(name))
    for name, dest in CODE.items():
        output[dest] = public_source(name, read(name))
    for name, dest in FIGURES.items():
        output[dest] = read(name)

    precision = load(PRECISION_RUN + "summary.json")
    for name, record in precision.items():
        if not re.fullmatch("[a-z0-9_]+", name):
            raise ValueError("Bad precision case name")
        result = read(PRECISION_RUN + name + "/result.json")
        trace = read(PRECISION_RUN + name + "/trace.jsonl.gz")
        if record["result_sha256"] != sha(result) or record["trace_sha256"] != sha(trace) or json.loads(result) != record["result"]:
            raise ValueError("Precision evidence mismatch: " + name)
    output[RESULT + "precision.json"] = encode(precision)

    reef = load(CABLE_RUN + "reef_random_001/summary.json")
    route = dict(method="geometry", heldout=len(reef["heldout"]), passed=sum(x["passed"] for x in reef["heldout"]),
                 straight_success_fraction=reef["heldout_straight"], weights=reef["weights"], cases=reef["heldout"])
    cable = [select(row, "reefs walked_clearance_m cable_clearance_m cable_radius_m cable_passed samples") for row in reef["physics"]]
    walk = load(CABLE_RUN + "reef_walk_001/summary.json")
    output[RESULT + "reef_research.json"] = encode(dict(route_planning=route, cable_minimum_radius_m=1.5,
        physical_cable=cable, fixed_joint_grasp=reef["grasp"],
        four_second_smoke=[select(row, "policy seconds samples min_bend_radius_m passed") for row in load(CABLE_RUN + "smoke_001/summary.json")],
        walking_pilot=select(walk, "weights history grasp straight validation laid wall_s")))

    feasibility = load(GAME_RUN + "feasibility_001/summary.json")
    for case in ("left", "center", "right", "control"):
        folder = GAME_RUN + "feasibility_001/" + case + "/"
        if sha(read(folder+"trace.csv")) != feasibility[case]["trace_sha256"]:
            raise ValueError("Feasibility trace mismatch: " + case)
    vision = {}
    for run in ("vision_001", "vision_003"):
        folder = GAME_RUN + run + "/"
        summary = load(folder + "summary.json")
        shots = [json.loads(row) for row in read(folder + "shots.jsonl").splitlines() if row.strip()]
        if sha(read(folder+"hockey_vision_policy.json")) != summary["checkpoint_sha256"]:
            raise ValueError("Vision checkpoint mismatch: " + run)
        for role, aggregate in summary["test"].items():
            tested = [row for row in shots if row["split"] == "test" and row["role"] == role]
            if (len(tested), sum(bool(row["returned"]) for row in tested)) != (aggregate["shots"], aggregate["returns"]):
                raise ValueError("Vision test mismatch: " + run + "/" + role)
        vision[run] = select(summary, "selected_lead_s checkpoint_sha256 test")
    calib = load(GAME_RUN + "vision_002/calibration_check.json")
    if (workspace / GAME_RUN / "vision_002/shots.jsonl").exists():
        raise ValueError("Review new calibration run evidence")
    vision["vision_002"] = dict(status="stopped_at_calibration", shots=0, check_error_mm=calib["check_error_mm"])
    fixture = load(GAME_RUN + "interactive_match_001/match_checked.json")
    buttons = load(GAME_RUN + "player_controls_001/installed_vision.json")
    output[RESULT + "hockey.json"] = encode(dict(feasibility=feasibility, vision=vision,
        scripted_controls=select(fixture, "side_rail_bounced pause_resume successive_goal_fixture_scores native_stop_recovery"),
        rendered_input_fixture=select(buttons, "rendered_displacement_px returned_across_center contacts pause_resume_faceoff")))

    conveyor = {}
    for run in ("hold_001", "variable_001", "variable_002", "variable_003", "variable_004"):
        folder = LINE_RUN + run + "/"
        rows = [json.loads(line) for line in read(folder + "episodes.jsonl").splitlines() if line.strip()]
        ids = {row["id"] for row in rows}
        traces = {p.name.removesuffix(".jsonl.gz") for p in (workspace / folder).glob("*.jsonl.gz")}
        if not ids <= traces or len(ids) != len(rows):
            raise ValueError("Conveyor journal mismatch: " + run)
        stats = dict(journaled=len(rows), unjournaled_traces=len(traces - ids), passed=sum(r["passed"] for r in rows),
                     cups_in_tolerance=sum(sum(r["cup_accuracy"]) for r in rows), cups=sum(len(r["doses_ml"]) for r in rows))
        if (workspace / folder / "summary.json").is_file():
            summary = load(folder + "summary.json")
            if rows != summary["episodes"]:
                raise ValueError("Conveyor summary differs: " + run)
            stats.update(finished_utc=summary["finished"], three_consecutive_pass=summary["complete"])
        stats["rounds"] = [dict(**select(r, "seed doses_ml cup_accuracy peak_spill passed wall_s"), targets_ml=r.get("targets_ml", [10.] * len(r["doses_ml"]))) for r in rows]
        conveyor[run] = stats
    output[RESULT + "conveyor.json"] = encode(conveyor)

    impacts = {}
    for run in "coh10 coh12 coh14 crown crown2 crown3 crown4 cup guo_run h11 h11v15 h16 paper_run spray water yokoi_run".split():
        lines = read("droplet_out/" + run + "/metrics.txt").decode().splitlines()
        match = re.search(r"t=([\d.]+)s\s+z=\[([-.\d]+),([-.\d]+)\]\s+spread=([\d.]+)m", lines[-1])
        if not match:
            raise ValueError("Unknown impact metric: " + run)
        t, lower, upper, spread = map(float, match.groups())
        impacts[run] = dict(samples=len(lines), last_t_s=t, z_min_m=lower, z_max_m=upper, max_radial_distance_m=spread)
    output[RESULT+"impact.json"] = encode(impacts)

    pilots = {}
    for group, names in (
        ("pour_policy_precision_v2", "pilot_001 pilot_002 pilot_003 pilot_004"),
        ("pour_policy_fast_v3", "pilot_001 pilot_002 pilot_003 pilot_004"),
        ("pour_policy_direct_v4", "pilot_001 pilot_002 pilot_003_diagnostics pilot_004_fixed_mouth_z022 pilot_005_meter_slow pilot_006_upright_lift_z022 pilot_007_planned_return_baseline pilot_008_planned_meter_baseline"),
    ):
        for run in names.split():
            data = load(f"droplet_out/{group}/{run}/results.json")
            fields = "seed target_ml received_ml error_ml tolerance_ml valid_physics termination_reason spilled_ml max_spilled_ml physical_time_s"
            pilots[group + "/" + run] = [select(row["result"], fields) for row in data["results"]]
    static = load("droplet_out/pour_policy_direct_v4/static_initial_001/summary.json")
    acceleration = {}
    for name in ("graph_equivalence", "graph_randomized_reset_check"):
        data = load("droplet_out/pour_policy_training/" + name + ".json")
        acceleration[name] = select(data, "test graph_frames numerically_identical maximum_position_component_deviation_m maximum_velocity_component_deviation_m_s adaptive_substeps_match_every_frame")
    benchmark = load("droplet_out/pour_policy_training/benchmark.json")
    response = load("droplet_out/pour_policy_adaptive_response/engineering_001/summary.json")
    output[RESULT+"pouring_pilots.json"] = encode(dict(engineering_runs=pilots, graph_checks=acceleration,
        nominal_benchmark=select(benchmark, "target_ml received_ml tolerance_ml physical_time_s wall_seconds particle_count mass_conserved"),
        adaptive_response_preflight=select(response, "episodes response_samples strict_task_passes new_goal_policy_trained"),
        static_control=select(static,
        "completed_at_utc completed_physical_steps physical_time_s initial_source_count maximum_mass_drift_kg all_states_finite maximum_source_outside_cavity_count")))
    return inputs, output

def prepare(workspace, project):
    inputs, output = collect(workspace)
    reference = json.loads((project / MANIFEST).read_bytes())
    if reference["inputs"] != inputs or reference["published"] != {k: sha(v) for k,v in output.items()}:
        raise ValueError("Inventory inputs or published content changed; review before updating the manifest")
    return list(output.items())

def check(project):
    expected = json.loads((project / MANIFEST).read_bytes())["published"]
    for name, digest in expected.items():
        data = (project / name).read_bytes()
        if not name.endswith(".png"):
            data = data.replace(b"\r\n", b"\n")
        if sha(data) != digest:
            raise ValueError("Inventory content differs: " + name)
