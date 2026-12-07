"""Independent offline audit for the fast non-contact transit & soft-throw study."""

import argparse
from datetime import datetime
import json
from pathlib import Path

from review_conveyor_landing_2d import (
    CATALOG,
    DEV,
    EVAL,
    HERE,
    aggregate,
    audit_order_2d,
    clear,
    digest,
    read,
    require,
)


def audit(run):
    protocol = read(run / "protocol.json")
    summary = read(run / "summary.json")
    freeze = read(run / "freeze.json")
    require(summary["complete"], "Incomplete study")
    seeds = protocol["seeds"]
    require(set(seeds) == set((*DEV, *EVAL)) and len(set(seeds.values())) == 5, "Invalid seeds")
    require(not {2026120501, 2026120502}.intersection(seeds.values()), "Pilot seed leaked into formal study")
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
    require(attempts == protocol["attempts"] == summary["attempts"] == 10 * len(CATALOG), "Attempt count mismatch")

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
        cand, act = stages[stage]["candidate"], stages[stage]["active"]
        c, a = cand["counts"], act["counts"]
        gates[stage] = dict(
            clear=clear(cand),
            no_regression=(
                all(c[k] >= a[k] for k in ("correct", "strict", "classified", "single_lifts"))
                and all(c[k] <= a[k] for k in ("wrong", "multi_lifts"))
            ),
            faster=c["correct"] / cand["physics_s"] >= 1.03 * a["correct"] / act["physics_s"],
            all_strict=all(c[k] == len(CATALOG) for k in ("strict", "correct", "classified", "detected", "single_lifts")),
        )

    eval_totals = {r: aggregate([stages[s][r] for s in EVAL]) for r in ("active", "candidate")}
    test_totals = {r: aggregate([stages[s][r] for s in EVAL[1:]]) for r in ("active", "candidate")}
    val_c, val_a = stages["val"]["candidate"], stages["val"]["active"]
    tc, ta = test_totals["candidate"], test_totals["active"]
    val_better = (
        val_c["counts"]["strict"] > val_a["counts"]["strict"]
        or val_c["counts"]["correct"] > val_a["counts"]["correct"]
        or val_c["counts"]["correct"] / val_c["physics_s"] >= 1.03 * val_a["counts"]["correct"] / val_a["physics_s"]
    )
    test_better = (
        tc["strict"] > ta["strict"]
        or tc["correct"] > ta["correct"]
        or (60 * tc["correct"] / tc["physics_s"]) >= 1.03 * (60 * ta["correct"] / ta["physics_s"])
    )
    eligible = (
        all(g["clear"] and g["no_regression"] for g in gates.values())
        and val_better
        and test_better
    )
    require(gates == summary["gates"] and eligible == summary["eligible"], "Gate calculation mismatch")
    require(summary["promoted"] == eligible, "Promotion flag mismatch")

    return dict(
        audited=True,
        attempts=attempts,
        selected=selected,
        eligible=eligible,
        promoted=summary["promoted"],
        gates=gates,
        dev_ranks=ranks,
        eval_totals=eval_totals,
        test_totals=test_totals,
        stages=stages,
        candidate_sha256=freeze["candidate_sha256"],
        active_sha256=protocol["active_sha256"],
    )


def markdown(report):
    lines = [
        "# 连续来料分拣 · 快速空程与柔投优化复核",
        "",
        f"共 {report['attempts']} 件次（10 单 × 44 件）。两张开发单冻结动作/落点配置，一张验证单与两张独立测试单逐件配对评测。",
        "",
        f"开发单选择：`{report['selected']}`。门槛判定：**{'通过并已自动升级默认播放模型' if report['promoted'] else '未通过（保持原默认模型）'}**。",
        "",
        "## 两张独立测试单合计（88 件）",
        "",
        "| 策略 | 分类正确 | 最终留存 | 严格通过 | 整批仿真秒 | 严格件/仿真分钟 | 方筐最高中心 mm | 圆筐最高中心 mm |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels = dict(candidate=f"候选 ({report['selected']})", active="原默认模型 (active)")
    for role in ("candidate", "active"):
        t = report["test_totals"][role]
        lines.append(
            f"| {labels[role]} | {t['classified']}/{t['pieces']} | {t['correct']}/{t['pieces']} | "
            f"{t['strict']}/{t['pieces']} | {t['physics_s']:.2f} | {t['strict_per_sim_min']:.2f} | "
            f"{t['box_z_max_mm']:.1f} | {t['round_z_max_mm']:.1f} |"
        )
    lines += ["", "## 三张评测单合计（132 件）", ""]
    lines += [
        "| 策略 | 分类正确 | 最终留存 | 严格通过 | 整批仿真秒 | 严格件/仿真分钟 | 方筐最高中心 mm | 圆筐最高中心 mm |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for role in ("candidate", "active"):
        t = report["eval_totals"][role]
        lines.append(
            f"| {labels[role]} | {t['classified']}/{t['pieces']} | {t['correct']}/{t['pieces']} | "
            f"{t['strict']}/{t['pieces']} | {t['physics_s']:.2f} | {t['strict_per_sim_min']:.2f} | "
            f"{t['box_z_max_mm']:.1f} | {t['round_z_max_mm']:.1f} |"
        )
    lines += ["", "## 逐单验收明细", ""]
    for stage in EVAL:
        c = report["stages"][stage]["candidate"]
        a = report["stages"][stage]["active"]
        flags = report["gates"][stage]
        status = "无回退且安全" if (flags["clear"] and flags["no_regression"]) else "未达标：" + "、".join(
            k for k in ("clear", "no_regression") if not flags[k]
        )
        lines.append(
            f"- **{stage}**：候选 {c['counts']['strict']}/44（{c['physics_s']:.2f} s，方筐最高 {c['z_max_mm']['box']:.1f} mm，圆筐最高 {c['z_max_mm']['round']:.1f} mm）"
            f" vs 原默认 {a['counts']['strict']}/44（{a['physics_s']:.2f} s）— {status}。"
        )
        for issue in c["failures"]:
            z_mm = 1000 * issue["post_pick_xyz_m"][2] if issue["post_pick_xyz_m"] else 0.0
            lines.append(
                f"  - 候选失败工件 #{issue['sequence']} `{issue['sku']}` ({'/'.join(issue['reasons'])})，"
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
    (folder / "FAST_SOFT_REVIEW.md").write_text(report_text, encoding="utf8")
    print(report_text)
