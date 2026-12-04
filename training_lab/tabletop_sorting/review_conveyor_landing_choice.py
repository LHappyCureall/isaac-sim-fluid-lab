"""Audit a completed landing-only calibration from its per-piece PhysX records."""

import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path

from clutter_stock import STOCK
from conveyor_general_stock import EXTRA_STOCK, _balanced_recipes


CATALOG = {**STOCK, **EXTRA_STOCK}
STAGES = ("dev_a", "dev_b", "val", "test_a", "test_b")
HERE = Path(__file__).resolve().parent
BRISK_SHA = "584057cbae1957cd42b3715d4f35761d88883403915bac9d2d96c7ef6d20b854"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def audit_order(folder, checkpoint, seed):
    summary = read(folder / "summary.json")
    picks = rows(folder / "picks.jsonl")
    graded = rows(folder / "results.jsonl")
    shipments = rows(folder / "outfeed.jsonl") if (folder / "outfeed.jsonl").exists() else []
    count = len(CATALOG)
    supply = list(_balanced_recipes(CATALOG, seed, count))
    supply_hash = sha256(b"".join(json.dumps(entry).encode("ascii") for entry in supply)).hexdigest()
    require(summary["finished"] and summary["requested"] == summary["admitted"] == count
            and summary["seed"] == seed and summary["supply_sha256"] == supply_hash
            and summary["model_sha256"] == digest(checkpoint), f"Stream identity mismatch in {folder}")
    require(len(graded) == len(picks) == count and
            [r["piece"] for r in picks] == list(range(1, count + 1)), f"Incomplete journal in {folder}")
    graded.sort(key=lambda r: r["source_sequence"])
    require([(r["source_sequence"], r["name"]) for r in graded] == [(n, item[0]) for n, item in supply],
            f"Source order differs from expected feed in {folder}")
    require(sorted(r["piece"] for r in graded) == list(range(1, count + 1)), f"Repeated pickup in {folder}")
    counts, bins, remaining = Counter(), {"round": Counter(), "box": Counter()}, Counter()
    expected_shipments = []
    failures = []
    lateral_errors = []
    visible = changed = 0
    adaptive = "conveyor_landing_choice" in read(checkpoint)
    for r in graded:
        tag = f"{folder.name} / piece {r['piece']} {r['name']}"
        pick = picks[r["piece"] - 1]
        require(all(r[k] == v for k, v in pick.items()), f"Pickup and final record differ at {tag}")
        require(r["expected"] == CATALOG[r["name"]][0] and
                0 <= r["admission_tick"] <= r["inspection_tick"] <= r["completion_tick"] <= r["assessment_tick"],
                f"Unexpected label or clock at {tag}")
        detected = r["predicted"] is not None
        classified = r["predicted"] == r["expected"]
        correct = r["final_bin"] == r["expected"]
        strict = correct and classified and r["dynamic"] and r["lifted_alone"] and r["target_settled"]
        require((correct, strict) == (r["correct"], r["strict"]), f"Final grade mismatch at {tag}")
        if r["dynamic"]:
            require(r["release_outside_front_rim"] and r["air_frames"] >= 4 and r["flight_mm"] >= 25
                    and r["release_forward_m_s"] > .12, f"Conflicting dynamic release evidence at {tag}")
        if detected:
            require(r["lifted_alone"] == (r["lifted_names"] == [r["body"]])
                    and r["multi_lift"] == (len(r["lifted_names"]) > 1), f"Lift labels conflict at {tag}")
            require(r["target_settled"] == (r["after_pick_bin"] == r["predicted"]),
                    f"Wrong post-pick containment grade at {tag}")
            throw_x = (.335 if r["predicted"] == "round" else .575) + r["lane_m"]
            error = abs(r["after_pick_xyz_m"][0] - throw_x) * 1000
            require(isfinite(error), f"Nonfinite measured final X at {tag}")
            lateral_errors.append(error)
            choice = r["landing_selection"]
            require(isclose(r["landing_aim_x_m"], throw_x, abs_tol=1e-9)
                    and isclose(r["landing_abs_x_error_mm"], error, abs_tol=1e-6)
                    and choice["used"] == (r["lane_m"] != r["scheduled_lane_m"])
                    and (not choice["used"] or (adaptive and choice["visible"])), f"Landing telemetry conflicts at {tag}")
            visible += int(choice["visible"])
            changed += int(choice["used"])
        marks = dict(pieces=1, detected=int(detected), classified=int(classified), strict=int(strict),
                     correct=int(correct), wrong=int(r["final_bin"] is not None and not correct),
                     single_lifts=int(r["lifted_alone"]), multi_lifts=int(r["multi_lift"]),
                     settled=int(r["target_settled"]), dynamic=int(r["dynamic"]),
                     contact_picks=int(r.get("return_finger_contact", False)), fallbacks=r["perception"]["camera_fallbacks"])
        counts.update(marks)
        bins[r["expected"]].update(marks)
        why = [name for name, passed in (("classification", classified), ("single_lift", r["lifted_alone"]),
               ("dynamic", r["dynamic"]), ("settled", r["target_settled"]), ("retained", correct),
               ("clear_return", not marks["contact_picks"]), ("camera", not marks["fallbacks"])) if not passed]
        if why:
            failures.append(dict(sequence=r["source_sequence"], sku=r["name"], reasons=why,
                                 final_bin=r["final_bin"], post_pick_xyz_m=r.get("after_pick_xyz_m")))
        reason = r["assessment"]
        if reason == "bin_capacity":
            expected_shipments.append((r["piece"], r["source_sequence"], r["name"], r["assessment_tick"], r["final_bin"]))
        elif reason == "end_of_stream" and r["final_bin"] is not None:
            remaining[r["final_bin"]] += 1
        else:
            require(reason in ("end_of_stream", "rejected") and r["final_bin"] is None, f"Invalid outfeed grade at {tag}")
    dispatched = [(s["piece"], s["source_sequence"], s["name"], s["tick"], s["final_bin"]) for s in shipments]
    require(all(s["reason"] == "bin_capacity" for s in shipments) and sorted(dispatched) == sorted(expected_shipments)
            and summary["shipped"] == sum(s["final_bin"] is not None for s in shipments)
            and dict(remaining) == summary["in_bins"], f"Outfeed or bin inventory mismatch in {folder}")
    for key in ("pieces", "detected", "classified", "correct", "wrong", "strict", "single_lifts", "multi_lifts"):
        require(summary[key] == counts[key], f"Summary {key} conflicts with piece grades in {folder}")
    travel = summary["travel"]
    require(travel["contact_picks"] == counts["contact_picks"] and travel["observed"] == counts["detected"]
            and summary["perception"]["camera_fallbacks"] == counts["fallbacks"], f"Safety totals differ in {folder}")
    max_idle = max((r["idle_error_m"] for r in picks if r["predicted"] is not None), default=0)
    require(isclose(max_idle, travel["max_idle_error_m"], abs_tol=1e-9) and visible > 0,
            f"Idle position or depth observation mismatch in {folder}")
    for key in ("approach_s", "return_s"):
        require(isclose(travel[key], sum(r.get(key, 0) for r in picks), abs_tol=1e-6), f"{key} differs in {folder}")
    require(isclose(summary["physics_s"], picks[-1]["completion_tick"]/120, abs_tol=.00051)
            and isfinite(summary["wall_s"]) and summary["wall_s"] > 0, f"Clock mismatch in {folder}")
    files = ["summary.json", "results.jsonl", "picks.jsonl"]
    if shipments:
        files.append("outfeed.jsonl")
    return dict(counts=dict(counts), by_expected_bin=bins, failures=failures, supply_sha256=supply_hash,
                evidence_sha256={name: digest(folder / name) for name in files},
                physics_s=summary["physics_s"], wall_s=summary["wall_s"], return_s=travel["return_s"],
                approach_s=travel["approach_s"], max_idle_error_m=travel["max_idle_error_m"],
                depth_visible=visible, lane_changes=changed,
                scored_x=len(lateral_errors), abs_post_pick_x_error_mm_sum=sum(lateral_errors))


def total(reports):
    counts = Counter()
    for report in reports:
        counts.update(report["counts"])
    sim_s = sum(r["physics_s"] for r in reports)
    wall_s = sum(r["wall_s"] for r in reports)
    scored = sum(r["scored_x"] for r in reports)
    return dict(**counts, physics_s=sim_s, wall_s=wall_s, strict_per_sim_min=60*counts["strict"]/sim_s,
                depth_visible=sum(r["depth_visible"] for r in reports), lane_changes=sum(r["lane_changes"] for r in reports),
                correct_per_sim_min=60*counts["correct"]/sim_s, scored_x=scored,
                post_pick_x_mae_mm=sum(r["abs_post_pick_x_error_mm_sum"] for r in reports)/scored if scored else None)


def audit(run):
    protocol = read(run / "protocol.json")
    freeze = read(run / "freeze.json")
    summary = read(run / "summary.json")
    require(summary["complete"], "Run incomplete")
    seeds = protocol["seeds"]
    require(set(seeds) == set(STAGES) and len(set(seeds.values())) == len(STAGES), "Reused or missing order seed")
    parent_file = run.parent / protocol["parent_file"]
    require(digest(run / "parent.json") == protocol["parent_sha256"] == digest(parent_file) == BRISK_SHA,
            "Brisk parent changed")
    for relative, checksum in protocol["prior_development_label_hashes"].items():
        require(digest(parent_file.parent / relative) == checksum, f"Calibration labels changed: {relative}")
    require(digest(run / "candidate.json") == freeze["candidate_sha256"] == digest(run / f"{freeze['selected']}.json"),
            "Frozen model and selected development role differ")
    default = run.parent / protocol["active_file"]
    require(digest(default) == protocol["active_sha256"], "Default playback checkpoint differs from run start")
    workspace = HERE.parents[1]
    external = {"cup_scene.py": workspace / "projects/franka_cup_cell/cup_scene.py",
                "panda_ik.py": workspace / "projects/franka_air_hockey/panda_ik.py",
                "vision.py": workspace / "training_lab/cup_handling/vision_training/vision.py"}
    for name, checksum in protocol["sources"].items():
        require(digest(run / "source_snapshot" / name) == checksum == digest(external.get(name, HERE / name)),
                f"Frozen/current source mismatch: {name}")
    frozen = datetime.fromisoformat(freeze["frozen_utc"]).timestamp()
    require(datetime.fromisoformat(protocol["created_utc"]).timestamp() <= frozen <=
            datetime.fromisoformat(summary["completed_utc"]).timestamp(), "Invalid run/freeze chronology")
    parent = read(run / "parent.json")
    results = {}
    for stage in STAGES:
        roles = set(protocol["profiles"]) | {"parent"} if stage.startswith("dev") else {"candidate", "parent"}
        for role in sorted(roles):
            checkpoint = run / f"{role}.json"
            model = read(checkpoint)
            selected = freeze["selected"] if role == "candidate" else role
            expected = parent if role == "parent" else {**parent, "conveyor_landing_choice":protocol["profiles"][selected]}
            require(model == expected, f"Model differs from declared landing profile at {role}")
            if stage in ("val", "test_a", "test_b"):
                # The first journal creation witnesses the first completed pickup, not first robot motion.
                first_file = run / f"{stage}_{role}" / "picks.jsonl"
                birth = getattr(first_file.stat(), "st_birthtime", None)
                if birth is not None:
                    require(frozen <= birth + .001, f"Freeze after start of evaluated pickup records: {stage}_{role}")
            results.setdefault(stage, {})[role] = audit_order(run / f"{stage}_{role}", checkpoint, seeds[stage])
    def clear(r):
        c = r["counts"]
        return c["detected"] == c["pieces"] and 0 <= r["max_idle_error_m"] <= .015 and all(
            c[k] == 0 for k in ("wrong", "multi_lifts", "fallbacks", "contact_picks"))

    ranks = {}
    for role in results["dev_a"]:
        group = [results[s][role] for s in ("dev_a", "dev_b")]
        t = total(group)
        ranks[role] = [all(clear(r) for r in group), t["strict"], min(r["counts"]["strict"] for r in group),
                       t["correct"], t["strict"]/t["physics_s"]]
    require(max(protocol["profiles"], key=ranks.get) == freeze["selected"] == summary["selected"]
            and ranks == freeze["development_ranks"], "Development-only selector choice or scores differ")
    totals = {role: total([results[s][role] for s in ("test_a", "test_b")]) for role in ("parent", "candidate")}
    new, old = totals["candidate"], totals["parent"]
    evaluation = [results[s]["candidate"] for s in ("val", "test_a", "test_b")]
    gates = {"every_eval_order_strict_and_clear": all(clear(r) and r["counts"]["strict"] == len(CATALOG)
                                                      for r in evaluation),
             "test_strict_count_improved": new["strict"] > old["strict"],
             "test_process_shorter": old["physics_s"] - new["physics_s"] >= .005}
    require(gates == summary["gates"] and all(gates.values()) == summary["goals_met"] and not summary["promoted"],
            "Aggregate acceptance differs")
    attempts = sum(r["counts"]["pieces"] for stage in results.values() for r in stage.values())
    require(attempts == protocol["physical_attempts"] == summary["attempts"] == 528, "Incomplete run budget")
    for role, metrics in summary["test_metrics"].items():
        for key, value in metrics.items():
            actual = totals[role].get(key)
            if key == "correct_per_wall_min":
                actual = 60*totals[role]["correct"]/totals[role]["wall_s"]
            require(actual is not None and isclose(actual, value, abs_tol=1e-6), f"Summary differs: {role} {key}")
    paired = {}
    for stage in ("val", "test_a", "test_b"):
        by_role = {role: {r["source_sequence"]:r for r in rows(run / f"{stage}_{role}" / "results.jsonl")}
                   for role in ("parent", "candidate")}
        changed = {"gained": [], "lost": []}
        for seq, previous in sorted(by_role["parent"].items()):
            candidate = by_role["candidate"][seq]
            if candidate["strict"] != previous["strict"]:
                bucket = "gained" if candidate["strict"] else "lost"
                changed[bucket].append(dict(sequence=seq, sku=candidate["name"]))
        paired[stage] = changed
    return dict(audited=True, attempts=attempts, gates=gates, goals_met=all(gates.values()), stages=results,
                paired_strict_changes=paired, test_totals=totals,
                selected=freeze["selected"], candidate_sha256=freeze["candidate_sha256"],
                parent_sha256=BRISK_SHA, default_sha256=digest(default), manifest_sha256=digest(run / "protocol.json"),
                freeze_sha256=digest(run / "freeze.json"))


def markdown(report):
    lines = ["# 短回程分拣 · 落点选择", "", "每张随机订单含 44 种工件，各一件。各组使用相同的来料顺序、初始朝向、横向偏移、颜色及质量。", "",
             "| 数据 | 策略 | 正确留存 | 严格通过 | 正确件/仿真分钟 | 仿真秒 | 本机秒 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    labels = {"val":"验证", "test_a":"独立 A", "test_b":"独立 B"}
    for stage, label in labels.items():
        for role, name in (("parent","原短回程"), ("candidate","落点候选")):
            r = total([report["stages"][stage][role]])
            lines.append(f"| {label} | {name} | {r['correct']}/{r['pieces']} | {r['strict']}/{r['pieces']} | "
                         f"{r['correct_per_sim_min']:.2f} | {r['physics_s']:.2f} | {r['wall_s']:.2f} |")
    lines.extend(["", "严格通过要求识别正确、单件抓起、筐沿外动态释放、投后连续 36 帧落稳，并在出筐交接或订单结束时仍留在正确筐。"])
    for role, name in (("parent","原短回程"), ("candidate","落点候选")):
        m = report["test_totals"][role]
        lines.append(f"\n{name}在两张独立单共 {m['pieces']} 件中严格通过 {m['strict']} 件，累计 {m['physics_s']:.2f} 仿真秒。")
        if m["scored_x"]:
            lines.append(f"在有投掷记录的 {m['scored_x']} 件中，动作末端的工件中心相对所选投掷通道的平均横向绝对偏差为 "
                         f"{m['post_pick_x_mae_mm']:.2f} mm。该指标包含腾空、碰撞和滚动后的位移。")
    lines.extend(["", "独立测试中落点候选的失败记录", ""])
    bad = [(label, issue) for stage,label in labels.items() if stage.startswith("test")
           for issue in report["stages"][stage]["candidate"]["failures"]]
    for label, issue in bad:
        lines.append(f"- {label}，第 {issue['sequence']} 件 `{issue['sku']}`，{', '.join(issue['reasons'])}")
    if not bad:
        lines.append("两单所有工件均通过。")
    n, p = report["test_totals"]["candidate"], report["test_totals"]["parent"]
    n_gained, n_lost = (sum(len(report["paired_strict_changes"][s][k]) for s in ("test_a", "test_b"))
                         for k in ("gained", "lost"))
    lines.extend(["", f"独立测试逐件配对有 {n_gained} 件从严格失败变为通过，{n_lost} 件从通过变为失败。",
                  f"候选有 {n['depth_visible']} 件获得可用深度观测，实际变更横向投掷通道 {n['lane_changes']} 次。"
                  f"严格通过件数变化 {n['strict'] - p['strict']:+d}，总流程时长变化 {n['physics_s'] - p['physics_s']:+.3f} 仿真秒。"
                  f"本轮联合目标{'通过' if report['goals_met'] else '未通过'}。"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Completed training run directory")
    args = parser.parse_args()
    report = audit(args.run)
    (args.run / "landing_audit.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    text = markdown(report)
    (args.run / "LANDING_REVIEW.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
