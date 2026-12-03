"""Refresh full labels, replay hashes and both protocol comparisons after generation finishes."""
import json
import time
from air_chunks import ROOT
R=ROOT/"results"
def wait(*paths):
    while not all(p.is_file() for p in paths):time.sleep(15)
def main():
    from air_trial_runner import summarize
    from air_study import run
    import air_official_eval
    import air_dual_summary
    trials=R/"air_method_trials";benchmark=R/"air_official_protocol"
    wait(trials/"selection.json")
    s=json.loads((trials/"selection.json").read_text())
    arms={t:list(dict.fromkeys(["air",*v])) for t,v in s["arms"].items()}
    # Freeze and hash the exact model inputs independently of final outputs.
    run("full",arms,output_dir=trials/"full_upstream",export_prompts=trials/"full_replay.jsonl.gz")
    wait(trials/"full_scores.json",trials/"full_labels.jsonl",benchmark/"full_scores.json",benchmark/"air_rival/comparison.json",
         R/"air_missing_fallback_predictions.jsonl",R/"air_run_manifest.json")
    _,rows=summarize("full",arms,trials/"full_upstream")
    with (trials/"full_labels.tmp").open("w") as f:
        for r in rows:f.write(json.dumps(r)+"\n")
    (trials/"full_labels.tmp").replace(trials/"full_labels.jsonl")
    air_official_eval.score("full")
    air_dual_summary.bundle(R/"air_dual_evidence.zip")
    print("all full protocol comparisons verified",flush=True)
if __name__=="__main__":main()
