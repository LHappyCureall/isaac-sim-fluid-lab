"""Recalculate line, quality and home checks from the actual per-frame partitions."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(run):
    from math import isclose
    protocol=json.loads((run/"protocol.json").read_text(encoding="utf8"))
    continuous=protocol.get("mode")=="constant_speed"
    for name,digest in protocol["source_sha"].items():
        assert sha(ROOT/name)==digest,name
    summary=json.loads((run/"summary.json").read_text(encoding="utf8"))
    with (run/"episodes.jsonl").open(encoding="utf8") as journal:
        episodes=[json.loads(line) for line in journal]
    assert summary["complete"] and len(episodes)==len({r["id"] for r in episodes})==len(protocol["seed_train"])+5
    assert [(r["role"],r["seed"]) for r in episodes]==(
        [("train",n) for n in protocol["seed_train"]]+[("val_base",protocol["seed_val"]),("val_candidate",protocol["seed_val"])]
        +[("test",n) for n in protocol["seed_test"]])
    model=json.loads((run/"frozen_policy.json").read_text(encoding="utf8"))
    tests=[r for r in episodes if r["role"]=="test"]
    val=[r for r in episodes if r["role"].startswith("val_")]
    def grade(r):
        return (not r["passed"],mean(abs(v-10) for v in r["doses_ml"]),r["peak_spill"])
    assert val[0]["initial_sha"]==val[1]["initial_sha"] and val[0]["viscosity"]==val[1]["viscosity"]
    assert val[1]["offsets"]==min([r for r in episodes if r["role"]=="train"],key=grade)["offsets"]
    assert min(val,key=grade)["role"]==model["role"]
    assert all(r["offsets"]==model["offsets"] for r in tests) and len({r["initial_sha"] for r in tests})==3
    assert summary["test"]==tests
    assert (run/"frozen_policy.json").stat().st_mtime_ns <= (run/(tests[0]["id"]+".jsonl.gz")).stat().st_mtime_ns
    quantum=protocol["quantum_ml"]
    period=round(protocol["period_s"]*60)
    action_frame=4*period+round((protocol["index_s"]+.2)*60)
    for row in episodes:
        trace=run/(row["id"]+".jsonl.gz")
        assert sha(trace)==row["trace_sha"]
        dispatched=[]
        peak=late=changed=upstream=0
        home=[]
        previous_y=None
        quiet_count=0
        with gzip.open(trace,"rt",encoding="utf8") as stream:
            for i,line in enumerate(stream,1):
                frame,phase,counts,travel,quiet,substeps,q,centers=json.loads(line)
                assert frame==i and len(counts)==7 and all(type(x) is int and x>=0 for x in counts)
                assert sum(counts)==protocol["initial_source_n"] and substeps>=4
                assert all(math.isfinite(x) for x in q) and all(math.isfinite(x) for c in centers for x in c)
                if frame==1: home_q=q
                quiet_count=quiet_count+1 if (max(abs(a-b) for a,b in zip(q,home_q))<1e-7 and counts[5]==0) else 0
                assert quiet==quiet_count
                ys=[c[1] for c in centers[1:]]
                assert all(isclose(a-b,protocol["pitch"],abs_tol=2e-6) for a,b in zip(ys,ys[1:]))
                slot=min((frame-1)//period,3)
                if continuous:
                    if previous_y is not None:
                        assert all(isclose((y-o)*60,protocol["speed_m_s"],abs_tol=1e-5) for y,o in zip(ys,previous_y))
                    assert isclose(travel, (frame/60)*protocol["speed_m_s"],abs_tol=1e-7)
                    upstream=max(upstream,max(counts[slot+1:4],default=0))
                previous_y=ys
                peak=max(peak,counts[-1])
                changed=max(changed,max((abs(a-b) for a,b in zip(dispatched,counts[:4])),default=0))
                if frame<=4*period and frame%period==0:
                    dispatched.append(counts[frame//period-1])
                if frame in (2*period,action_frame):
                    home.append(quiet>=12)
                if frame==action_frame:
                    end=counts.copy()
                if frame>action_frame:
                    late=max(late,max(abs(a-b) for a,b in zip(end[:4],counts[:4])))
        assert frame==action_frame+120 and len(dispatched)==4
        doses=[n*quantum for n in end[:4]]
        assert all(isclose(a,b,abs_tol=1e-9) for a,b in zip(doses,row["doses_ml"]))
        assert row["final_partition"]==end and home==row["home"]
        assert [round(t*60) for t in row["physical_batch_s"]]==[2*period,action_frame-2*period]
        assert peak==row["peak_spill"] and changed==row["after_dispatch_change_particles"] and late==row["late_change_particles"]
        if continuous: assert upstream==row["upstream_peak_particles"]
        passed=(max(abs(v-10) for v in doses)<=.5 and all(home) and peak<=1 and changed==late==upstream==0
                and max(row["physical_batch_s"])<=24.)
        assert passed==row["passed"]
    results={"audit":"all journals and per-frame SHA/partitions, dose, downstream change, belt and home checked",
             "mode":protocol.get("mode","indexed"),"frozen_role":model["role"],"episodes_verified":len(episodes),
             "test_lots_passed":sum(r["passed"] for r in tests),"test_lots":len(tests),"test_cups":4*len(tests),
             "cups_in_tolerance":sum(sum(r["cup_accuracy"]) for r in tests),
             "max_spill_particles":max(r["peak_spill"] for r in tests),
             "max_post_change_particles":max(r["late_change_particles"] for r in tests),
             "max_change_after_dispatch":max(r["after_dispatch_change_particles"] for r in tests),
             "action_seconds_per_pair":tests[0]["physical_batch_s"],
             "mean_wall_seconds_per_four_cups":mean(r["wall_s"] for r in tests),"by_position":[]}
    for j,label in enumerate(protocol["batch_order"]):
        doses=[r["doses_ml"][j] for r in tests]
        results["by_position"].append(dict(label=label,doses_ml=doses,min_ml=min(doses),max_ml=max(doses),
               mae_ml=mean(abs(x-10) for x in doses),worst_ml=max(abs(x-10) for x in doses),
               in_tolerance=sum(abs(d-10)<=.5 for d in doses)))
    assert results["test_lots_passed"]==summary["passing_lots"] and results["cups_in_tolerance"]==summary["test_cups_in_tolerance"]
    text=json.dumps(results,indent=2,allow_nan=False)
    (run/"verified_results.json").write_text(text,encoding="utf8")
    mode = "匀速不停带" if continuous else "间歇送料"
    report = [f"# 每杯 10 mL · {mode}实测", "",
              f"训练、验证和测试共 {len(episodes)} 次四杯连续分装。独立测试使用三个新初态，共六批、十二杯。"
              f"每杯要求 9.5–10.5 mL。合格 {results['cups_in_tolerance']}/12 杯，"
              f"同时满足精度、时间、洒水和稳定条件的四杯连续测试为 {results['test_lots_passed']}/3。", "",
              "|杯序|独立初态 1、2、3 的实收量（mL）|平均绝对误差（mL）|最大绝对误差（mL）|合格|",
              "|---|---|---:|---:|---:|"]
    for pos in results["by_position"]:
        actual = "、".join(f"{v:.3f}" for v in pos["doses_ml"])
        report.append(f"|{pos['label']}|{actual}|{pos['mae_ml']:.3f}|{pos['worst_ml']:.3f}|{pos['in_tolerance']}/3|")
    first,second=results["action_seconds_per_pair"]
    report += ["", f"第一批用时 {first:.2f} 仿真秒，第二批含最后出站用时 {second:.2f} 秒。"
               f"全程洒水峰值 {results['max_spill_particles']} 粒。独立测试平均每四杯计算用时 "
               f"{results['mean_wall_seconds_per_four_cups']:.1f} 实际秒，含末尾 2 秒仿真观察。",
               "", "计量来自移动杯内的仿真水粒子。试管以运动学模型预握，传送带按指定位置驱动杯座。"
               "这里只验证了单管连续四杯和小幅初态、黏度变化，试管自动补液、杯座打滑和硬件传感器需另行测试。"]
    (run/"REPORT.md").write_text("\n".join(report)+"\n",encoding="utf8")
    print(text)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    summarize(parser.parse_args().run.resolve())
