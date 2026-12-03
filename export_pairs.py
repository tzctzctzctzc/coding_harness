"""Export the two prespecified paired outcomes with inspectable predictions."""
import csv
import json
from prepare import RESULTS,load_jsonl

def export():
    plan=json.loads((RESULTS/"frozen_comparison.json").read_text())
    manifest=json.loads((RESULTS/"manifest.json").read_text())["hold"]
    truth={r["id"]:r["gold"].strip() for r in load_jsonl(RESULTS/"hold_references.jsonl")}
    repos={r["id"]:r["repo"] for r in load_jsonl(RESULTS/"hold_inputs.jsonl")}
    fields=["model","task_id","repository","protocol","reference","baseline_prediction","method_prediction","baseline_correct","method_correct","delta"]
    with (RESULTS/"hold_paired_predictions.csv").open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for model,contrasts,ids in [("1.5B",[plan["primary"],plan["secondary"]],manifest),("7B",[plan["seven_b_replication"]["contrast"]],manifest)]:
            for base,treat in contrasts:
                preds=[{r["id"]:r["predictions"][0].strip() for r in load_jsonl(RESULTS/f"hold_{model}_{m}_n1.jsonl")} for m in (base,treat)]
                for tid in ids:
                    a,b=[p[tid] for p in preds];gold=truth[tid]
                    writer.writerow(dict(model=model, task_id=tid, repository=repos[tid],protocol=base,reference=gold,baseline_prediction=a,method_prediction=b,
                        baseline_correct=int(a==gold),method_correct=int(b==gold),delta=int(b==gold)-int(a==gold)))
if __name__=="__main__":export()

