"""Audit the replay, accuracy correction and early-observation study without running physics."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path

from conveyor_barrel_refinement import infer_correction
from review_conveyor_landing_choice import CATALOG, audit_order, digest, read, require, rows, total


HERE = Path(__file__).resolve().parent
REPLAYS = {"replay_a": ("test_a", "barrel_small"), "replay_b": ("test_b", "pentagon_large")}
EVAL = ("val", "test_a", "test_b")
ROLES = ("parent", "accuracy", "fast", "active")


def audit_actions(folder, role, failures=None):
    records = rows(folder / "results.jsonl")
    by_sequence = {item["sequence"]: item for item in failures or []}
    marks = Counter()
    for row in records:
        timings = row["perception"]
        frames = timings.get("early_frames", 0)
        confirmed = timings.get("early_confirmed", 0)
        require(0 <= confirmed <= frames <= 1 and (role == "fast" or not frames),
                f"Invalid early confirmation at {folder.name} / {row['piece']}")
        marks.update(early_frames=frames, early_confirmed=confirmed,
                     early_unconfirmed=frames-confirmed, early_confirmed_strict_fail=int(confirmed and not row["strict"]),
                     wait_s=timings["wait_sim_s"])
        if row["source_sequence"] in by_sequence:
            issue = by_sequence[row["source_sequence"]]
            issue["motion"] = {k:row.get(k) for k in (
                "release_outside_front_rim", "release_forward_m_s", "air_frames", "flight_mm",
                "highest_preopen_m", "lifted_alone", "target_settled", "after_pick_speed_m_s")}
            issue["early_confirmed"] = bool(confirmed)
            issue["extra_lane_guard"] = row.get("landing_selection", {}).get("guard_used", False)
        if row["predicted"] is None:
            continue
        choice = row["landing_selection"]
        guarded = choice.get("guard_used", False)
        corrected = row["predicted"] != row["initial_kind"]
        if role in ("accuracy", "fast"):
            require(guarded == (choice["unguarded_lane_m"] != row["lane_m"]),
                    f"Guard lane telemetry mismatch at {folder.name} / {row['piece']}")
        else:
            require(not guarded and not corrected, f"Correction applied to control in {folder}")
        if corrected:
            require((row["initial_kind"], row["predicted"]) == ("box", "round"),
                    f"Unexpected category change in {folder}")
        if guarded:
            require(choice["visible"] and row["predicted"] == "box" and choice["lowest_lane_m"] == row["lane_m"],
                    f"Unexpected clearance override in {folder}")
        marks.update(barrel_changes=int(corrected), clearance_changes=int(guarded),
                     barrel_correction_right=int(corrected and row["predicted"] == row["expected"]),
                     guarded_strict_pass=int(guarded and row["strict"]))
    return dict(marks)


def clear(report):
    c = report["counts"]
    return (c["detected"] == c["pieces"] and 0 <= report["max_idle_error_m"] <= .015
            and all(c[k] == 0 for k in ("wrong", "multi_lifts", "contact_picks", "fallbacks")))


def rank(report):
    c = report["counts"]
    return [clear(report), c["strict"], c["correct"], -report["physics_s"]]


def replay_detail(folder, sku, profile):
    row, = (r for r in rows(folder / "results.jsonl") if r["name"] == sku)
    detail = {k: row.get(k) for k in ("source_sequence", "expected", "initial_kind", "predicted", "strict",
            "correct", "dynamic", "target_settled", "after_pick_xyz_m", "scheduled_lane_m", "lane_m",
            "landing_selection", "final_bin")}
    if sku == "barrel_small":
        image = dict(z=row["camera_top_m"], shape_extra_v1=row["optical_outline"])
        initial = row.get("initial_kind", row["predicted"])
        result, _, _ = infer_correction(image, initial, row["commanded_grasp_z_m"], row["confidence"], profile)
        detail["same_observation_reclassification"] = dict(initial=initial, prediction=result,
            top_m=image["z"], outline=image["shape_extra_v1"], changed=result != initial)
    return detail


def audit(run):
    protocol = read(run / "protocol.json")
    summary = read(run / "summary.json")
    freeze = read(run / "freeze.json")
    require(summary["complete"], "Incomplete study")
    old = run.parent / protocol["parent_run"]
    old_seeds = read(old / "protocol.json")["seeds"]
    seeds = protocol["seeds"]
    require(set(seeds) == set(REPLAYS) | set(EVAL) and len(set(seeds.values())) == 5, "Invalid seeds")
    old_ids = set()
    for other in run.parent.glob("conveyor_*/protocol.json"):
        if other.parent != run and other.stat().st_mtime < (run/"protocol.json").stat().st_mtime:
            previous = read(other).get("seeds", {})
            old_ids.update(previous.values() if isinstance(previous, dict) else previous)
    require(not old_ids.intersection(seeds[s] for s in EVAL), "Evaluation seed reused")
    checks = {role: digest(run / f"{role}.json") for role in ROLES}
    require(checks == freeze["model_sha256"] == protocol["model_sha256"] and
            digest(old / "candidate.json") == checks["parent"], "Checkpoint mismatch")
    source_roots = {"cup_scene.py": HERE.parents[1] / "projects/franka_cup_cell",
                    "panda_ik.py": HERE.parents[1] / "projects/franka_air_hockey",
                    "vision.py": HERE.parent / "cup_handling/vision_training"}
    for name, checksum in protocol["sources"].items():
        require(digest(run/"source_snapshot"/name) == digest(source_roots.get(name, HERE)/name) == checksum,
                f"Changed frozen source {name}")
    parent, accuracy, fast = [read(run / f"{role}.json") for role in ROLES[:3]]
    require(accuracy == dict(parent, conveyor_barrel_refinement=accuracy["conveyor_barrel_refinement"],
                             conveyor_landing_guard=accuracy["conveyor_landing_guard"])
            and fast == dict(accuracy, conveyor_early_scan=fast["conveyor_early_scan"]), "Ablation mismatch")
    for path, checksum in accuracy["conveyor_barrel_refinement"]["label_sha256"].items():
        require(digest(run.parent / path) == checksum, f"Changed training labels at {path}")
    frozen = datetime.fromisoformat(freeze["frozen_utc"]).timestamp()
    require(datetime.fromisoformat(protocol["created_utc"]).timestamp() <= frozen
            <= datetime.fromisoformat(summary["completed_utc"]).timestamp(), "Invalid freeze time")
    stages, replay_cases = {}, {}
    for stage in (*REPLAYS, *EVAL):
        roles = ROLES[:2] if stage in REPLAYS else ROLES
        require(set(protocol["schedule"][stage]) == set(roles), f"Unexpected roles on {stage}")
        stages[stage] = {}
        for role in roles:
            folder = run / f"{stage}_{role}"
            require(read(folder/"summary.json") == summary["results"][stage][role], "Stored rollup mismatch")
            if stage.startswith("test"):
                birth = getattr((folder/"picks.jsonl").stat(), "st_birthtime", None)
                require(birth is None or frozen <= birth + .001, "Test pickup recorded before freeze")
            report = audit_order(folder, run / f"{role}.json", seeds[stage])
            report["actions"] = audit_actions(folder, role, report["failures"])
            report["triggered"] = [
                dict(sequence=r["source_sequence"], sku=r["name"], classification=r["initial_kind"] != r["predicted"],
                     clearance=r["landing_selection"].get("guard_used", False), strict=r["strict"])
                for r in rows(folder / "results.jsonl") if r["predicted"] is not None and
                (r["initial_kind"] != r["predicted"] or r["landing_selection"].get("guard_used", False))]
            stages[stage][role] = report
        if stage in REPLAYS:
            target, sku = REPLAYS[stage]
            historical = old / (target+"_candidate")
            require(seeds[stage] == old_seeds[target] and read(historical/"summary.json")["supply_sha256"]
                    == stages[stage]["parent"]["supply_sha256"], "Historical supply mismatch")
            profile = accuracy["conveyor_barrel_refinement"]
            replay_cases[stage] = {"sku": sku, "historical": replay_detail(historical, sku, profile),
                                   **{r:replay_detail(run / f"{stage}_{r}", sku, profile) for r in roles}}

    attempts = sum(r["counts"]["pieces"] for group in stages.values() for r in group.values())
    require(attempts == protocol["attempts"] == summary["attempts"] == 704, "Incomplete physical orders")
    ranks = {role:rank(stages["val"][role]) for role in ("accuracy", "fast")}
    selected = max(ranks, key=ranks.get)
    require(ranks == freeze["ranks"] and selected == summary["selected"] == freeze["selected"]
            and checks[selected] == freeze["candidate_sha256"], "Validation-only selection differs")
    gates = {}
    for stage in EVAL:
        candidate, active, parent = (stages[stage][r] for r in (selected, "active", "parent"))
        c, a = candidate["counts"], active["counts"]
        gates[stage] = dict(all_strict=all(c[k] == len(CATALOG) for k in
            ("strict", "detected", "classified", "correct", "single_lifts")), clear=clear(candidate),
            faster=c["correct"]/candidate["physics_s"] >= 1.03*a["correct"]/active["physics_s"],
            no_slower_than_parent=candidate["physics_s"] <= parent["physics_s"])
    eligible = all(all(g.values()) for g in gates.values())
    require(gates == summary["gates"] and eligible == summary["eligible"], "Release gate differs")
    totals = {}
    for role in ROLES:
        group = [stages[s][role] for s in EVAL[1:]]
        actions = Counter()
        for report in group:
            actions.update(report["actions"])
        totals[role] = dict(**total(group), actions=dict(actions))
    default_sha = digest(run.parent / protocol["active_file"])
    require(default_sha == checks["active"] or (eligible and default_sha == checks[selected]),
            "Unexpected playback checkpoint")
    return dict(audited=True, attempts=attempts, eligible=eligible, selected=selected, gates=gates, stages=stages,
                test_totals=totals, replay_cases=replay_cases, model_sha256=checks, default_sha256=default_sha,
                protocol_sha256=digest(run/"protocol.json"), freeze_sha256=digest(run/"freeze.json"))


def markdown(report):
    lines = ["# 连续来料分拣 · 分类、落稳和提前观察", "",
             f"共 {report['attempts']} 件次。两张既有订单用于复现，另抽一张验证单选策略，两张独立单用于测试。",
             "", "## 同单故障复现", ""]
    for case in report["replay_cases"].values():
        before, after = case["parent"], case["accuracy"]
        def describe(row):
            z = row.get("after_pick_xyz_m")
            height = f"，投后中心高度 {1000*z[2]:.1f} mm" if z else ""
            return f"{row['predicted']}，严格{'通过' if row['strict'] else '失败'}{height}"
        lines.append(f"- `{case['sku']}` 历史为 {describe(case['historical'])}。本轮原策略复跑为 "
                     f"{describe(before)}，修正策略为 {describe(after)}。")
        if case["sku"] == "barrel_small":
            his = case["historical"]["same_observation_reclassification"]
            rep = before["same_observation_reclassification"]
            lines.append(f"  将冻结修正器应用到保存的同帧相机轮廓和高度，历史观测为 {his['initial']} → "
                         f"{his['prediction']}，原策略复跑的观测为 {rep['initial']} → {rep['prediction']}。"
                         f"这两次离线再判没有产生额外物理回合。实际修正策略的初判为 {after['initial_kind']}，"
                         f"分类修正器{'触发' if after['initial_kind'] != after['predicted'] else '未触发'}。")
        else:
            reproduced = "再次出现" if not before["strict"] else "此次未出现"
            guard = after["landing_selection"].get("guard_used", False)
            lines.append(f"  对这一件，历史严格失败{reproduced}，修正策略的堆高保护"
                         f"{'触发了改投' if guard else '未改投'}。")
    lines += ["", "## 两张独立订单合计", "",
              "| 策略 | 分类正确 | 最终留存 | 严格通过 | 整单仿真秒 | 本机秒 | 严格件/仿真分钟 | 投后横向偏差 mm |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    labels = dict(parent="上轮落点策略", accuracy="分类和落稳修正", fast="修正＋提前观察", active="播放基准")
    for role in ROLES:
        t = report["test_totals"][role]
        lines.append(f"| {labels[role]} | {t['classified']}/{t['pieces']} | {t['correct']}/{t['pieces']} | "
                     f"{t['strict']}/{t['pieces']} | {t['physics_s']:.2f} | {t['wall_s']:.2f} | "
                     f"{t['strict_per_sim_min']:.2f} | {t['post_pick_x_mae_mm']:.2f} |")
    p, a, f = [report["test_totals"][role] for role in ROLES[:3]]
    lines += ["", f"分类和落稳修正使严格通过数变化 {a['strict']-p['strict']:+d}，总仿真秒数变化 "
              f"{a['physics_s']-p['physics_s']:+.3f}。再打开提前观察，严格通过数变化 {f['strict']-a['strict']:+d}，"
              f"总仿真秒数变化 {f['physics_s']-a['physics_s']:+.3f}。横向误差计至动作末帧，包含碰撞与滚动。", ""]
    for role, metrics in (("accuracy",a), ("fast",f)):
        actions = metrics["actions"]
        lines.append(f"- {labels[role]}触发分类修正 {actions['barrel_changes']} 件，其中分类正确 "
                     f"{actions['barrel_correction_right']} 件。堆高保护改投 {actions['clearance_changes']} 件，"
                     f"其中严格通过 {actions['guarded_strict_pass']} 件。")
        if role == "fast":
            triggered = [f"{s} 第 {e['sequence']} 件 `{e['sku']}`" for s in EVAL[1:]
                         for e in report["stages"][s][role]["triggered"] if e["clearance"]]
            if triggered:
                lines.append("  发生额外改投的独立测试件为" + "、".join(triggered) + "。")
            lines.append(f"- 提前拍摄 {actions['early_frames']} 次，确认 {actions['early_confirmed']} 次，"
                         f"有提前帧但未确认 {actions['early_unconfirmed']} 次。提前确认后严格失败 "
                         f"{actions['early_confirmed_strict_fail']} 件。取件工位等待从 "
                         f"{a['actions']['wait_s']:.3f} 变为 {actions['wait_s']:.3f} 仿真秒。")
    selected = report["selected"]
    lines += ["", "## 验收", "",
              f"验证选择 `{selected}`。验证和两张独立订单的联合门槛{'通过' if report['eligible'] else '未通过'}。", ""]
    for stage in EVAL:
        row = report["stages"][stage][selected]
        flags = report["gates"][stage]
        gate_names = dict(all_strict="44 件全部严格通过", clear="检测与回程检查",
                          faster="每仿真分钟正确留存数较播放基准至少提高 3%",
                          no_slower_than_parent="整单仿真时间至多等于上轮策略")
        failed_gates = "、".join(label for key, label in gate_names.items() if not flags[key])
        issues = "、".join(f"{r['sequence']} {r['sku']} ({'/'.join(r['reasons'])})" for r in row["failures"])
        lines.append(f"- {stage} 严格通过 {row['counts']['strict']}/{row['counts']['pieces']}，"
                     f"整单 {row['physics_s']:.3f} 仿真秒。" +
                     (f"涉及 {issues}。" if issues else "") +
                     (f"未达条件为{failed_gates}。" if failed_gates else "该单全部达标。"))
        for issue in row["failures"]:
            if "dynamic" in issue["reasons"] and issue["motion"]["air_frames"] is not None:
                m = issue["motion"]
                lines.append(f"  `{issue['sku']}` 的释放后有效腾空记录为 {m['air_frames']} 帧，"
                             f"有效前飞 {m['flight_mm']:.2f} mm，交接或订单结束时记录的筐位为 "
                             f"`{issue['final_bin']}`。")
            if "settled" in issue["reasons"] and issue["post_pick_xyz_m"]:
                lines.append(f"  `{issue['sku']}` 投后中心高度为 {1000*issue['post_pick_xyz_m'][2]:.2f} mm，"
                             f"末帧速度 {issue['motion']['after_pick_speed_m_s']:.4f} m/s，筐内判据的高度上限为 165 mm。")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    folder = parser.parse_args().run.resolve()
    result = audit(folder)
    audit_text = json.dumps(result, indent=2, allow_nan=False)+"\n"
    report_text = markdown(result)
    (folder/"audit.json").write_text(audit_text, encoding="utf8")
    (folder/"RECOVERY_REVIEW.md").write_text(report_text, encoding="utf8")
    print(report_text)
