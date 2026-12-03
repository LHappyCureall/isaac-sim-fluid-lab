"""Export the verified, aggregate RGB-D conveyor experiment of 2026-12-03."""
import hashlib
import json
import math


RESULT = "results/conveyor_refined_20261203.json"
COLLECTION = "conveyor_outlines_20261203_211914_144909"
EVALUATION = "conveyor_refined_20261203_214033_682636"
COLLECTION_SHA = {
    "protocol.json": "c1ca4781752113bb4b72aa1702bd4f5e0b0acc5c00d7f1da23a6acd9a8d468a2",
    "summary.json": "744c4270e552fed070b9cfc524d396ffd051585578de57e2507f7ec73bf99e59",
    "independent_audit.json": "53f30a12d94a0732d5a0af8b86a2a404a826f5083e47a1767b4887296195f115",
}
EVALUATION_SHA = {
    "protocol.json": "5d0426bbac9beb4f1b7934dabc8b1afdc6f8b6631bc063d2a84ed4e26934c961",
    "summary.json": "fb2d77603b62aa4a69164db22410a467af03ce7c95b058a12bf4bb5802f52248",
    "freeze.json": "98f9931331d039a4df4c0e0bbe42710f630c0259395f8ac8253f174526815f99",
    "independent_audit.json": "d49c40141cdb5e51c2dddbedd2dc83efcbcbe052b689f1766a56c12e84d08b19",
}
METRICS = ("pieces", "detected", "classified", "single_lifts", "correct", "strict",
           "wrong", "multi_lifts", "physics_s", "wall_s", "correct_per_sim_min")
PUBLIC_SHA = "1b069d6a84d520f0e67d172cbacc9db12bb89dca3754f23ac3689ba43aa973e2"


def verified(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Changed conveyor evidence: {path.name}")
    return raw


def read_run(directory, digests):
    records = {name: json.loads(verified(directory / name, digest)) for name, digest in digests.items()}
    for name, digest in records["protocol.json"]["sources"].items():
        verified(directory / "source_snapshot" / name, digest)
    if not records["summary.json"]["complete"] or not records["independent_audit.json"]["audit_passed"]:
        raise ValueError("Completed, audited conveyor evidence is required")
    return records


def serialize(report):
    return (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def prepare(workspace):
    runs = workspace / "training_lab/runs/tabletop_sorting"
    capture_files = read_run(runs / COLLECTION, COLLECTION_SHA)
    capture = capture_files["independent_audit.json"]
    records = read_run(runs / EVALUATION, EVALUATION_SHA)
    audit, summary = records["independent_audit.json"], records["summary.json"]
    if (capture["training"], capture["calibration"], capture["attempts"]) != (176, 88, 264):
        raise ValueError("Unexpected physical collection size")
    if (audit["orders"], audit["physical_attempts"], summary["eligible"], audit["eligible"]) != (18, 792, False, False):
        raise ValueError("Unexpected evaluation or promotion status")
    if (records["protocol.json"]["collection"] != COLLECTION or audit["completed_summary_sha256"] != EVALUATION_SHA["summary.json"]
            or audit["freeze_sha256"] != EVALUATION_SHA["freeze.json"]):
        raise ValueError("Evaluation inputs or independent audit binding disagree")
    metrics = {}
    for role in ("active", "previous", "candidate"):
        row = summary["test_metrics"][role]
        independent = audit["performance"][role]
        if not all(math.isclose(row[key], independent[key], rel_tol=1e-12) for key in METRICS):
            raise ValueError(f"Independent evaluation differs for {role}")
        metrics[role] = {key: row[key] for key in METRICS}
        metrics[role]["correct_per_sim_min"] = round(row["correct_per_sim_min"], 3)
    candidate_by_order = {}
    failures = {}
    for split in ("validation", "test_a", "test_b", "test_c"):
        name = split + "_candidate"
        row = audit["shas_and_metrics"][name]["stats"]
        candidate_by_order[split] = {key: row[key] for key in ("pieces", "classified", "correct", "strict")}
        if split.startswith("test"):
            for reason, counts in audit["failures"][name]["reasons"].items():
                for part, count in counts.items():
                    failures.setdefault(reason, {})[part] = failures.get(reason, {}).get(part, 0) + count
    payload = {
        "verified_on": summary["completed_utc"][:10],
        "task": "simulated_rolling_conveyor_round_vs_box",
        "selected_box_landing": audit["selected"],
        "promoted": summary["eligible"],
        "collection": {"physical_orders": len(capture["orders"]), "fit_pieces": capture["training"],
                       "calibration_pieces": capture["calibration"]},
        "evaluation": {"physical_orders": audit["orders"], "piece_attempts": audit["physical_attempts"],
                       "distinct_variants_per_order": records["protocol.json"]["distinct_catalog_variants"]},
        "held_out_metrics": metrics,
        "candidate_by_order": candidate_by_order,
        "held_out_candidate_strict_failures": failures,
        "audit_sha256": {"collection": COLLECTION_SHA["independent_audit.json"],
                         "evaluation": EVALUATION_SHA["independent_audit.json"]},
    }
    return RESULT, serialize(payload)


def check(repo):
    report = json.loads((repo / RESULT).read_bytes())
    if hashlib.sha256(serialize(report)).hexdigest() != PUBLIC_SHA:
        raise ValueError("Unexpected public conveyor result; check approved aggregate fields and values")
