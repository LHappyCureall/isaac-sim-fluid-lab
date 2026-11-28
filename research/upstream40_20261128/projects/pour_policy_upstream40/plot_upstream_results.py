"""Draw only completed, hash-bound upstream40 engineering and fresh paired results."""
import argparse,hashlib,importlib.util,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for p in [ROOT/"_cache/pour_training/plot_deps"]:
    if p.is_dir():sys.path.insert(0,str(p))

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding="utf8"))
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--run",type=Path,required=True);parser.add_argument("--output",type=Path,required=True);parser.add_argument("--check-only",action="store_true")
    args=parser.parse_args();run=args.run.resolve();selected=run/"upstream40_selected.json";data=read(selected)
    path=Path(__file__).with_name("curate_upstream_results.py");spec=importlib.util.spec_from_file_location("upstream_plot_curator",path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    expected=module.build_summary(run);normalize=lambda x:{k:v for k,v in x.items() if k!="record_created_at_utc"}
    if normalize(expected)!=normalize(data):raise ValueError("Selected summary differs from completed independently audited evidence")
    if args.check_only:print("PASS: completed actual evidence and selected metrics");return
    if args.output.exists() and any(args.output.iterdir()):raise ValueError("Use a fresh named plot directory")
    os.environ.setdefault("MPLCONFIGDIR",str(ROOT/"_cache/pour_training/matplotlib"))
    import matplotlib;matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    engineering=[r for r in data["cases"] if r["phase"].startswith("engineering")]
    stage="test" if data["actual_case_counts"]["test"] else "validation"
    rows=[r for r in data["cases"] if r["phase"]==stage];seeds=sorted({r["seed"] for r in rows})
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout="constrained")
    ax=axes[0,0];xs=list(range(len(engineering)));colors=["#168b77" if r["refine_feasible"] else "#c8514c" for r in engineering]
    ax.axhspan(39.5,40.5,color="#d8eee7");ax.axhline(40,color="#323b46",lw=1)
    ax.scatter(xs,[r["received_ml"] for r in engineering],c=colors,s=38)
    ax.set_xticks(xs,[r["run_label"].replace("_001","")+"\n"+str(r["seed"]) for r in engineering],rotation=35,ha="right",fontsize=7)
    ax.set(ylabel="Settled received volume (mL)",title=f"All {len(engineering)} seen engineering attempts (failures retained)")
    palette={"baseline":"#6c7885","candidate":"#167bb2"};role_rows={role:[next(r for r in rows if r["seed"]==seed and r["role"]==role) for seed in seeds] for role in palette}
    for role,rs in role_rows.items():
        x=[i+(-.12 if role=="baseline" else .12) for i in range(len(rs))]
        axes[0,1].plot(x,[r["error_ml"] for r in rs],"o-",color=palette[role],label=role,ms=4,lw=1)
        axes[1,0].plot(x,[r["physical_action_seconds"] for r in rs],"o-",color=palette[role],label=role,ms=4,lw=1)
        axes[1,1].bar(x,[r["peak_all_label_spill_particles"] for r in rs],width=.23,color=palette[role],label=role)
    axes[0,1].axhspan(-.5,.5,color="#d8eee7");axes[0,1].axhline(0,color="#323b46",lw=.8)
    axes[0,1].set(ylabel="Signed volume error (mL)",title=f"Fresh paired {stage}: every declared condition")
    axes[0,1].legend(frameon=False)
    axes[1,0].axhline(24,color="#c8514c",ls="--",lw=1,label="24 s deadline")
    axes[1,0].set(ylabel="Raw physical lift-to-home duration (s)",title="Full return and 12 quiet frames; post excluded")
    axes[1,0].legend(frameon=False)
    axes[1,1].axhline(1,color="#c8514c",ls="--",lw=1)
    axes[1,1].set(ylabel="Peak spilled particles across all labels",title="At most 1 grain; same particle mass throughout")
    axes[1,1].set_ylim(0,max([2]+[r["peak_all_label_spill_particles"]+1 for r in rows]))
    for ax in [axes[0,1],axes[1,0],axes[1,1]]:ax.set_xticks(range(len(seeds)),[str(s) for s in seeds],rotation=35,ha="right",fontsize=8);ax.grid(axis="y",alpha=.2)
    fig.suptitle("40 mL coarse-stop / gentle-retract engineering and frozen evaluation | 2026-11-28",fontsize=13)
    args.output.mkdir(parents=True);image=args.output/"upstream40_results.png";fig.savefig(image,dpi=170);plt.close(fig)
    meta={"kind":"upstream40_actual_plot_v1","selected_summary_sha256":sha(selected),"overall_audit_sha256":sha(run/"overall_audit.json"),"plotter_source_sha256":sha(__file__),"curator_source_sha256":sha(path),"actual_case_counts":data["actual_case_counts"],"image_sha256":sha(image),"no_synthetic_or_previous_result_substitution":True}
    (args.output/"upstream40_results.json").write_text(json.dumps(meta,indent=2)+"\n");print(json.dumps(meta))
if __name__=="__main__":main()
