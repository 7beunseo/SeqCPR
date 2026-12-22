"""Export completed nine-alpha Item CPR Aux evidence without running training."""
import argparse, csv, hashlib, json, shutil
from pathlib import Path
from statistics import mean, stdev
ROOT=Path(__file__).resolve().parents[1]
DATASETS=("beauty","sports","yelp","ml1m","kuairand")
GRID=(0.025,0.075,0.1,0.125,0.25,0.5,1.0,1.5,2.0)
SEEDS=(26112103,26112104,26112105)
ALIASES={"auc":"AUC","mrr":"MRR","ndcg5":"NDCG@5","ndcg10":"NDCG@10"}
def main():
    ap=argparse.ArgumentParser();ap.add_argument("source",type=Path);args=ap.parse_args()
    out=ROOT/"results"; evidence=out/"item_aux_evidence"
    summaries={};manifest=[];rows=[]
    for ds in DATASETS:
        folder=args.source/ds/"item_aux"
        choice=json.loads((folder/"ALPHA_SELECTION.json").read_text())
        trials=[json.loads((folder/"tuning"/f"alpha-{a:g}"/"VALID_RESULT.json").read_text()) for a in GRID]
        winner=max(trials,key=lambda t:(t["best"],-t["epoch"],-t["alpha"]))
        assert winner["alpha"]==choice["alpha"]
        groups={}
        for seed in SEEDS:
            result=json.loads((folder/"runs"/f"seed-{seed}"/"TEST_RESULT.json").read_text())
            assert result["alpha"]==choice["alpha"] and result["seed"]==seed and result["dataset"]==ds
            assert result["test_used_for_selection"] is False
            policies=result["policies"] if ds=="kuairand" else {"catalog":result["metrics"]["metrics"]}
            for policy,metrics in policies.items():
                metrics={ALIASES.get(k,k):v for k,v in metrics.items()}
                groups.setdefault(policy,[]).append(metrics)
                rows.append(dict(dataset=ds,policy=policy,seed=seed,alpha=choice["alpha"],**metrics))
        summaries[ds]=dict(alpha=choice["alpha"],n=3,valid_trials=9,policies={policy:{k:dict(mean=mean(v[k] for v in values),sd=stdev(v[k] for v in values)) for k in values[0]} for policy,values in groups.items()})
        sources=[folder/"PLAN.json",folder/"ALPHA_SELECTION.json",*folder.glob("tuning/*/VALID_RESULT.json"),*folder.glob("runs/*/TEST_RESULT.json")]
        for source in sources:
            rel=source.relative_to(args.source);dest=evidence/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
            manifest.append(dict(path=dest.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
    (out/"ITEM_CPR_AUX_SUMMARY.json").write_text(json.dumps(summaries,indent=2),encoding="utf-8")
    (out/"ITEM_CPR_AUX_MANIFEST.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    fields=["dataset","policy","seed","alpha","AUC","MRR","NDCG@5","NDCG@10","Hit@5","Hit@10"]
    with (out/"ITEM_CPR_AUX_TEST_RESULTS.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    lines=["# Item CPR Aux — nine-alpha VALID selection", "", "3 training seeds; mean ± sample standard deviation. KuaiRand rows use logged candidate lists.", "", "| Dataset | Evaluation | Alpha | AUC | MRR | NDCG@5 | NDCG@10 |", "|---|---|---:|---:|---:|---:|---:|"]
    for ds,s in summaries.items():
        for policy,metrics in s["policies"].items():
            vals=[f"{metrics[k]['mean']:.5f} ± {metrics[k]['sd']:.5f}" for k in fields[4:8]]
            lines.append("| "+" | ".join([ds,policy,str(s["alpha"]),*vals])+" |")
    (out/"ITEM_CPR_AUX_RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("Verified 45 VALID results and 15 three-seed TEST results; exported",len(rows),"evaluation rows")
if __name__=="__main__":main()
