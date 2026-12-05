"""Independent offline audit for the 2D depth-guided landing & dome refinement study."""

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
HERE = Path(__file__).resolve().parent
DEV = ("dev_a", "dev_b")
EVAL = ("val", "test_a", "test_b")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def audit_order_2d(folder, checkpoint, seed):
    summary = read(folder / "summary.json")
    picks = rows(folder / "picks.jsonl")
    graded = rows(folder / "results.jsonl")
    shipments = rows(folder / "outfeed.jsonl") if (folder / "outfeed.jsonl").exists() else []
    model = read(checkpoint)
    count = len(CATALOG)
    supply = list(_balanced_recipes(CATALOG, seed, count))
    supply_hash = sha256(b"".join(json.dumps(entry).encode("ascii") for entry in supply)).hexdigest()
    require(
        summary["finished"]
        and summary["requested"] == summary["admitted"] == count
        and summary["seed"] == seed
        and summary["supply_sha256"] == supply_hash
        and summary["model_sha256"] == digest(checkpoint),
        f"Stream identity mismatch in {folder}",
    )
    require(
        len(graded) == len(picks) == count and [r["piece"] for r in picks] == list(range(1, count + 1)),
        f"Incomplete journal in {folder}",
    )
    graded.sort(key=lambda r: r["source_sequence"])
    require(
        [(r["source_sequence"], r["name"]) for r in graded] == [(n, item[0]) for n, item in supply],
        f"Source order differs from expected feed in {folder}",
    )
    counts, bins, remaining = Counter(), {"round": Counter(), "box": Counter()}, Counter()
    expected_shipments, failures, lateral_errors = [], [], []
    z_max = {"round": 0.0, "box": 0.0}
    row_counts = {"round": Counter(), "box": Counter()}
    visible = changed = dome_overrides = 0
    uses_2d = "conveyor_landing_2d" in model
    uses_dome = "conveyor_dome_refinement" in model
    for r in graded:
        tag = f"{folder.name} / piece {r['piece']} {r['name']}"
        pick = picks[r["piece"] - 1]
        require(all(r[k] == v for k, v in pick.items()), f"Pickup and final record differ at {tag}")
        require(
            r["expected"] == CATALOG[r["name"]][0]
            and 0 <= r["admission_tick"] <= r["inspection_tick"] <= r["completion_tick"] <= r["assessment_tick"],
            f"Unexpected label or clock at {tag}",
        )
        detected = r["predicted"] is not None
        classified = r["predicted"] == r["expected"]
        correct = r["final_bin"] == r["expected"]
        strict = correct and classified and r["dynamic"] and r["lifted_alone"] and r["target_settled"]
        require((correct, strict) == (r["correct"], r["strict"]), f"Final grade mismatch at {tag}")
        if r["dynamic"]:
            require(
                r["release_outside_front_rim"]
                and r["air_frames"] >= 4
                and r["flight_mm"] >= 25
                and r["release_forward_m_s"] > 0.12,
                f"Conflicting dynamic release evidence at {tag}",
            )
        if detected:
            require(
                r["lifted_alone"] == (r["lifted_names"] == [r["body"]])
                and r["multi_lift"] == (len(r["lifted_names"]) > 1),
                f"Lift labels conflict at {tag}",
            )
            require(r["target_settled"] == (r["after_pick_bin"] == r["predicted"]), f"Containment mismatch at {tag}")
            throw_x = (0.335 if r["predicted"] == "round" else 0.575) + r["lane_m"]
            error = abs(r["after_pick_xyz_m"][0] - throw_x) * 1000
            require(isfinite(error), f"Nonfinite measured final X at {tag}")
            lateral_errors.append(error)
            if r["after_pick_xyz_m"][2] > z_max[r["predicted"]]:
                z_max[r["predicted"]] = r["after_pick_xyz_m"][2]
            choice = r["landing_selection"]
            require(
                isclose(r["landing_aim_x_m"], throw_x, abs_tol=1e-9)
                and isclose(r["landing_abs_x_error_mm"], error, abs_tol=1e-6),
                f"Landing X telemetry conflicts at {tag}",
            )
            if uses_2d:
                require("chosen_row" in choice and "valid_targets" in choice, f"Missing 2D telemetry at {tag}")
                row_counts[r["predicted"]][choice["chosen_row"]] += 1
            visible += int(choice["visible"])
            changed += int(choice["used"])
            if r["initial_kind"] != r["predicted"]:
                require(r["initial_kind"] == "box" and r["predicted"] == "round", f"Unexpected override at {tag}")
                if uses_dome:
                    dome_overrides += 1
        marks = dict(
            pieces=1,
            detected=int(detected),
            classified=int(classified),
            strict=int(strict),
            correct=int(correct),
            wrong=int(r["final_bin"] is not None and not correct),
            single_lifts=int(r["lifted_alone"]),
            multi_lifts=int(r["multi_lift"]),
            settled=int(r["target_settled"]),
            dynamic=int(r["dynamic"]),
            contact_picks=int(r.get("return_finger_contact", False)),
            fallbacks=r["perception"]["camera_fallbacks"],
        )
        counts.update(marks)
        bins[r["expected"]].update(marks)
        why = [
            name
            for name, passed in (
                ("classification", classified),
                ("single_lift", r["lifted_alone"]),
                ("dynamic", r["dynamic"]),
                ("settled", r["target_settled"]),
                ("retained", correct),
                ("clear_return", not marks["contact_picks"]),
                ("camera", not marks["fallbacks"]),
            )
            if not passed
        ]
        if why:
            failures.append(
                dict(
                    sequence=r["source_sequence"],
                    sku=r["name"],
                    reasons=why,
                    final_bin=r["final_bin"],
                    post_pick_xyz_m=r.get("after_pick_xyz_m"),
                    air_frames=r.get("air_frames"),
                    flight_mm=r.get("flight_mm"),
                )
            )
        reason = r["assessment"]
        if reason == "bin_capacity":
            expected_shipments.append((r["piece"], r["source_sequence"], r["name"], r["assessment_tick"], r["final_bin"]))
        elif reason == "end_of_stream" and r["final_bin"] is not None:
            remaining[r["final_bin"]] += 1
        else:
            require(reason in ("end_of_stream", "rejected") and r["final_bin"] is None, f"Invalid outfeed at {tag}")
    dispatched = [(s["piece"], s["source_sequence"], s["name"], s["tick"], s["final_bin"]) for s in shipments]
    require(
        all(s["reason"] == "bin_capacity" for s in shipments)
        and sorted(dispatched) == sorted(expected_shipments)
        and summary["shipped"] == sum(s["final_bin"] is not None for s in shipments)
        and dict(remaining) == summary["in_bins"],
        f"Outfeed mismatch in {folder}",
    )
    for key in ("pieces", "detected", "classified", "correct", "wrong", "strict", "single_lifts", "multi_lifts"):
        require(summary[key] == counts[key], f"Summary {key} mismatch in {folder}")
    travel = summary["travel"]
    require(
        travel["contact_picks"] == counts["contact_picks"]
        and travel["observed"] == counts["detected"]
        and summary["perception"]["camera_fallbacks"] == counts["fallbacks"],
        f"Safety totals mismatch in {folder}",
    )
    return dict(
        counts=dict(counts),
        bins={k: dict(v) for k, v in bins.items()},
        physics_s=summary["physics_s"],
        wall_s=summary["wall_s"],
        max_idle_error_m=travel["max_idle_error_m"],
        supply_sha256=supply_hash,
        post_pick_x_mae_mm=sum(lateral_errors) / len(lateral_errors) if lateral_errors else 0.0,
        z_max_mm={k: round(v * 1000, 2) for k, v in z_max.items()},
        row_counts={k: dict(v) for k, v in row_counts.items()},
        visible=visible,
        changed=changed,
        overrides=dome_overrides,
        failures=failures,
    )


def clear(report):
    c = report["counts"]
    return (
        c["detected"] == c["pieces"]
        and 0 <= report["max_idle_error_m"] <= 0.015
        and all(c[k] == 0 for k in ("wrong", "multi_lifts", "contact_picks", "fallbacks"))
    )


def aggregate(reports):
    counts = Counter()
    for r in reports:
        counts.update(r["counts"])
    physics_s = sum(r["physics_s"] for r in reports)
    wall_s = sum(r["wall_s"] for r in reports)
    return dict(
        **counts,
        physics_s=round(physics_s, 3),
        wall_s=round(wall_s, 2),
        correct_per_sim_min=round(60 * counts["correct"] / physics_s, 3),
        strict_per_sim_min=round(60 * counts["strict"] / physics_s, 3),
        box_z_max_mm=max(r["z_max_mm"]["box"] for r in reports),
        round_z_max_mm=max(r["z_max_mm"]["round"] for r in reports),
    )


def audit(run):
    protocol = read(run / "protocol.json")
    summary = read(run / "summary.json")
    freeze = read(run / "freeze.json")
    require(summary["complete"], "Incomplete study")
    seeds = protocol["seeds"]
    require(set(seeds) == set((*DEV, *EVAL)) and len(set(seeds.values())) == 5, "Invalid seeds")
    old_ids = set()
    for other in run.parent.glob("conveyor_*/protocol.json"):
        if other.parent != run and other.stat().st_mtime < (run / "protocol.json").stat().st_mtime:
            previous = read(other).get("seeds", {})
            old_ids.update(previous.values() if isinstance(previous, dict) else previous)
    require(not old_ids.intersection(seeds.values()), "Seed reused from earlier protocol")

    source_roots = {
        "cup_scene.py": HERE.parents[1] / "projects/franka_cup_cell",
        "panda_ik.py": HERE.parents[1] / "projects/franka_air_hockey",
        "vision.py": HERE.parent / "cup_handling/vision_training",
    }
    for name, checksum in protocol["sources"].items():
        require(
            digest(run / "source_snapshot" / name) == digest(source_roots.get(name, HERE) / name) == checksum,
            f"Changed frozen source {name}",
        )
    for path, checksum in protocol["dome_profile"]["label_sha256"].items():
        require(digest(run.parent / path) == checksum, f"Changed dome training labels at {path}")

    frozen_ts = datetime.fromisoformat(freeze["frozen_utc"]).timestamp()
    require(
        datetime.fromisoformat(protocol["created_utc"]).timestamp()
        <= frozen_ts
        <= datetime.fromisoformat(summary["completed_utc"]).timestamp(),
        "Invalid freeze timestamp",
    )

    stages = {}
    for stage, roles in protocol["schedule"].items():
        stages[stage] = {}
        for role in roles:
            folder = run / f"{stage}_{role}"
            require(read(folder / "summary.json") == summary["results"][stage][role], f"Rollup mismatch in {folder}")
            if stage in EVAL:
                birth = getattr((folder / "picks.jsonl").stat(), "st_birthtime", None)
                require(birth is None or frozen_ts <= birth + 0.001, f"Eval pickup before freeze in {folder}")
            stages[stage][role] = audit_order_2d(folder, run / f"{role}.json", seeds[stage])

    attempts = sum(r["counts"]["pieces"] for group in stages.values() for r in group.values())
    require(attempts == protocol["attempts"] == summary["attempts"] == 13 * len(CATALOG), "Attempt count mismatch")

    def dev_rank(role):
        grp = [stages[s][role] for s in DEV]
        strict = sum(r["counts"]["strict"] for r in grp)
        return [
            all(clear(r) for r in grp),
            strict,
            min(r["counts"]["strict"] for r in grp),
            sum(r["counts"]["correct"] for r in grp),
            strict / sum(r["physics_s"] for r in grp),
        ]

    profiles = list(protocol["profiles"])
    ranks = {r: dev_rank(r) for r in profiles}
    selected = max(profiles, key=ranks.get)
    require(selected == freeze["selected"] == summary["selected"], "Dev selection mismatch")
    require(digest(run / "candidate.json") == digest(run / f"{selected}.json") == freeze["candidate_sha256"], "Candidate SHA mismatch")

    gates = {}
    for stage in EVAL:
        cand, act, par = (stages[stage][r] for r in ("candidate", "active", "parent"))
        c, a = cand["counts"], act["counts"]
        gates[stage] = dict(
            all_strict=all(c[k] == len(CATALOG) for k in ("strict", "detected", "classified", "correct", "single_lifts")),
            clear=clear(cand),
            faster=c["correct"] / cand["physics_s"] >= 1.03 * a["correct"] / act["physics_s"],
            no_slower_than_parent=cand["physics_s"] <= par["physics_s"] + 0.25,
        )
    eligible = all(all(v.values()) for v in gates.values())
    require(gates == summary["gates"] and eligible == summary["eligible"], "Gate calculation mismatch")

    eval_totals = {r: aggregate([stages[s][r] for s in EVAL]) for r in ("active", "parent", "candidate")}
    test_totals = {r: aggregate([stages[s][r] for s in EVAL[1:]]) for r in ("active", "parent", "candidate")}
    return dict(
        audited=True,
        attempts=attempts,
        selected=selected,
        eligible=eligible,
        gates=gates,
        dev_ranks=ranks,
        eval_totals=eval_totals,
        test_totals=test_totals,
        stages=stages,
        candidate_sha256=freeze["candidate_sha256"],
        parent_sha256=protocol["parent_sha256"],
        active_sha256=protocol["active_sha256"],
    )


def markdown(report):
    lines = [
        "# 连续来料分拣 · 二维深度落点与曲面穹顶复核",
        "",
        f"共 {report['attempts']} 件次（13 单 × 44 件）。两张开发单冻结二维落点配置，一张验证单和两张独立测试单逐件配对评测。",
        "",
        f"开发单选择：`{report['selected']}`。联合替换门槛：**{'全部通过（可升级默认播放模型）' if report['eligible'] else '未通过'}**。",
        "",
        "## 两张独立测试单合计（88 件）",
        "",
        "| 策略 | 分类正确 | 最终留存 | 严格通过 | 整批仿真秒 | 严格件/仿真分钟 | 方筐最高中心 mm | 圆筐最高中心 mm |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels = dict(candidate="二维落点＋穹顶复核", parent="上轮提前观察策略", active="当前播放基准")
    for role in ("candidate", "parent", "active"):
        t = report["test_totals"][role]
        lines.append(
            f"| {labels[role]} | {t['classified']}/{t['pieces']} | {t['correct']}/{t['pieces']} | "
            f"{t['strict']}/{t['pieces']} | {t['physics_s']:.2f} | {t['strict_per_sim_min']:.2f} | "
            f"{t['box_z_max_mm']:.1f} | {t['round_z_max_mm']:.1f} |"
        )
    lines += ["", "## 逐单验收明细", ""]
    for stage in EVAL:
        c = report["stages"][stage]["candidate"]
        p = report["stages"][stage]["parent"]
        a = report["stages"][stage]["active"]
        flags = report["gates"][stage]
        status = "全部达标" if all(flags.values()) else "未达标：" + "、".join(k for k, v in flags.items() if not v)
        lines.append(
            f"- **{stage}**：候选 {c['counts']['strict']}/44（{c['physics_s']:.2f} s，方筐最高 {c['z_max_mm']['box']:.1f} mm，圆筐最高 {c['z_max_mm']['round']:.1f} mm）"
            f" vs 上轮 {p['counts']['strict']}/44（{p['physics_s']:.2f} s）vs 基准 {a['counts']['strict']}/44（{a['physics_s']:.2f} s）— {status}。"
        )
        for issue in c["failures"]:
            z_mm = 1000 * issue["post_pick_xyz_m"][2] if issue["post_pick_xyz_m"] else 0.0
            lines.append(
                f"  - 失败工件 #{issue['sequence']} `{issue['sku']}` ({'/'.join(issue['reasons'])})，"
                f"中心高度 {z_mm:.1f} mm，腾空 {issue['air_frames']} 帧 / {issue['flight_mm']} mm。"
            )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    folder = parser.parse_args().run.resolve()
    result = audit(folder)
    (folder / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    report_text = markdown(result)
    (folder / "LANDING_2D_REVIEW.md").write_text(report_text, encoding="utf8")
    print(report_text)
