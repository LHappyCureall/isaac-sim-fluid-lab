"""Plot the independently checked first dual-cup calibration and its held-out doses."""
import argparse
import json
from pathlib import Path
import sys
from statistics import mean


def plot(out):
    from matplotlib import use
    use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    result=json.loads((out/"paired_results.json").read_text())
    if result["trace_review"] is not True or result["episodes_reviewed"]!=18:
        raise ValueError("Complete the trace review first")
    rows=[json.loads(line) for line in (out/"episodes.jsonl").read_text().splitlines()]
    fig, panels=plt.subplots(1,3,figsize=(12.2,4.1),layout="constrained")
    train=panels[0]
    for i, color in enumerate(("#23798b","#dc8737")):
        curve=[mean(abs(r["errors_ml"][i]) for r in rows if r["role"]==f"train{n}") for n in range(4)]
        train.plot(range(1,5),curve,"o-",color=color,label=f"Cup {'AB'[i]}")
    train.set(title="Calibration · two starts per round", xlabel="Training round",ylabel="Mean absolute error (mL)",xticks=[1,2,3,4])
    train.axhspan(0,.5,color="#d6edda")
    train.set_ylim(bottom=0)
    train.legend()
    for i,(ax,target) in enumerate(zip(panels[1:],(20,25))):
        ax.axhspan(target-.5,target+.5,color="#d6edda",label="Acceptance band")
        ax.axhline(target,color="#527255",linestyle="--",linewidth=1)
        for j,seed in enumerate(sorted(r["seed"] for r in result["candidate"]["cases"])):
            x=[j-.12,j+.12]
            doses=[next(r["doses_ml"][i] for r in result[role]["cases"] if r["seed"]==seed)
                   for role in ("baseline","candidate")]
            ax.plot(x,doses,color="#c0c4c6",lw=1.4)
            ax.scatter(x,doses,c=["#73808a","#166c86"],s=40,zorder=3)
        ax.set(title=f"Cup {'AB'[i]} · target {target} mL", ylabel="Final received (mL)",
               xlabel="Independent paired initial state",xticks=[0,1,2],xticklabels=["1","2","3"],xlim=(-.45,2.45))
    panels[-1].legend(handles=[Line2D([],[],color=c,marker="o",linestyle="none",label=l)
                              for c,l in [("#73808a","Baseline"),("#166c86","Candidate")]],loc="best")
    for ax in panels:
        ax.grid(axis="y",alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Sequential two-cup dispensing · A then B from the same tube")
    fig.savefig(out/"two_cup_results.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run",type=Path)
    args=ap.parse_args()
    deps=Path(__file__).resolve().parents[2]/"_cache/pour_training/plot_deps"
    if deps.is_dir():
        sys.path.insert(0,str(deps))
    plot(args.run)
