"""Reconstruct the headline result from frozen selections and per-task scores."""
from collections import defaultdict
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import zipfile
from air_chunks import ROOT,dataset
from air_compare import cluster_interval

R=ROOT/"results";T=R/"air_method_trials";O=R/"air_official_protocol"
PUB={"cceval":37.97,"repoapi":50.69}
def read(path):return json.loads(path.read_text())
def lines(path):
    with path.open() as f:yield from map(json.loads,f)
def pair(rows,choice,control,field,case_ids):
    data={}
    for row in rows:
        if row["id"] not in case_ids:continue
        key=row["arm"] if "policy" not in row else row["arm"]+"/"+row["policy"]
        if key not in (choice,control):continue
        entry=data.setdefault(row["id"],dict(repo=row["repo"]))
        if key in entry:raise ValueError(("duplicate label",row["id"],key))
        entry[key]=int(row[field])
    assert set(data)==case_ids and all(choice in r and control in r for r in data.values())
    grouped=defaultdict(lambda:[0,0,0])
    wins=losses=0
    for r in data.values():
        v=grouped[r["repo"]];v[0]+=1;v[1]+=r[control];v[2]+=r[choice]
        wins+=r[choice]>r[control];losses+=r[choice]<r[control]
    n=len(data);m=sum(v[2] for v in grouped.values());base=sum(v[1] for v in grouped.values())
    return dict(n=n,correct=m,baseline_correct=base,em=round(100*m/n,4),baseline_em=round(100*base/n,4),
                gain_pp=round(100*(m-base)/n,4),wins=wins,losses=losses,
                repo_ci95=cluster_interval([(n,y-x) for n,x,y in grouped.values()]),repo_counts=grouped)
def verify_official():
    from air_official_eval import get_rows
    for tag in PUB:
        pred={}
        for r in lines(O/(tag+"_predictions.jsonl")):
            key=(r["id"],r["arm"]);assert key not in pred;pred[key]=r
        for r in get_rows(tag):
            for a,ids in r["arms"].items():
                item=pred.pop((r["id"],a),None)
                if item is None:continue
                h=hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()
                assert item["sha256"]==h and item["visible"]==r["visible"]
                assert item["input_tokens"]==len(ids) and len(ids)+r["out"]<=2048
                assert 0<=item["generated_tokens"]<=item["max_output"]==r["out"]
        assert not pred
def verify_paper():
    predictions={}
    for tag in PUB:
        for r in lines(T/("full_upstream/"+tag+"_full.jsonl")):
            key=tag,r["id"],r["arm"]
            assert key not in predictions and r["execution"]=="upstream"
            assert r["input_tokens"]==r["engine_input_tokens"]<=8000 and 0<=r["generated_tokens"]<=48
            predictions[key]=r["sha256"]
    with gzip.open(T/"full_replay.jsonl.gz","rt") as stream:
        for row in map(json.loads,stream):
            v=row["prompt"];v=v if isinstance(v,str) else json.dumps(v,separators=(",",":"))
            prefix=row["regex"]+"\0" if row["regex"] else ""
            assert hashlib.sha256((prefix+v).encode()).hexdigest()==row["sha256"]
            for tag,i,arm,repo,choice in row["assignments"]:assert predictions.pop((tag,i,arm))==row["sha256"]
    assert not predictions
def build():
    import air_benchmark_score as benchmark
    from air_score import score
    methods=read(T/"selection.json")["choices"];official=read(O/"selection.json")
    ref={t:{s["metadata"]["task_id"]:s for s in dataset(t)} for t in PUB}
    panel=read(R/"larger_panel_ids.json");fallback=list(lines(R/"air_missing_fallback_predictions.jsonl"))
    benchmark.initialize();verify_official();verify_paper()
    stages={}
    for protocol,choices,path,control,field in [("published_benchmark",official,O/"full_labels.jsonl","rg1/raw","em"),
                                              ("aircoder_8k",methods,T/"full_labels.jsonl","air/raw","paper")]:
        out={}
        for tag,choice in choices.items():
            rows=[r for r in lines(path) if r["tag"]==tag]
            for r in rows:
                if "text" not in r:raise ValueError("Missing scored completion text, refresh scores before bundling")
                v=benchmark.evaluate((tag,r["id"],r["text"])) if field=="em" else score(ref[tag][r["id"]]["groundtruth"],r["text"])
                assert r[field]==int(v)
            if protocol=="aircoder_8k" and tag=="cceval":
                for r in fallback:
                    assert r["execution"]=="upstream" and r["output_tokens"]<=48
                    for key in {choice,control}:
                        rows.append(dict(tag=tag,id=r["id"],repo=r["repo"],arm=key,paper=int(score(ref[tag][r["id"]]["groundtruth"],r["text"]))))
            ids=set(ref[tag]);parts=dict(full=ids,fresh=ids-set(panel[tag]["dev"])-set(panel[tag]["confirm"]),development=ids&set(panel[tag]["dev"]),confirmation=ids&set(panel[tag]["confirm"]))
            out[tag]=dict(method=choice,baseline=control,subsets={s:pair(rows,choice,control,field,ids) for s,ids in parts.items()})
            matched_policy=control.split("/")[0]+"/"+choice.split("/")[1]
            if tag=="repoapi" and matched_policy!=control:
                out[tag]["same_output_policy"]=dict(baseline=matched_policy,subsets={
                    s:pair(rows,choice,matched_policy,field,ids) for s,ids in parts.items()})
            if protocol=="aircoder_8k":
                out[tag].update(paper_reported_em=PUB[tag],difference_to_paper_pp=round(out[tag]["subsets"]["full"]["em"]-PUB[tag],4))
        stages[protocol]=out
    rival=O/"air_rival/comparison.json"
    if rival.is_file():
        for tag,record in read(rival).items():
            section=stages["published_benchmark"][tag]
            full=section["subsets"]["full"]
            assert record["ours"]==full["correct"] and record["full_n"]==full["n"] and record["method"]==section["method"]
            section["aircoder_r_same_budget"]=record
    (R/"air_dual_protocol_scores.json").write_text(json.dumps(stages,indent=2))
    for p,tasks in stages.items():
        for tag,v in tasks.items():print(p,tag,v["method"],v["subsets"]["full"]["em"],v["subsets"]["full"]["gain_pp"],v.get("difference_to_paper_pp"),flush=True)
def bundle(path):
    build()
    from air_selected_harness import replay
    for protocol in ("paper","official"):
        replay(protocol,R/("air_selected_"+protocol+".jsonl.gz"))
    pack_verified(path)

def pack_verified(path):
    from air_score import source
    tmp=path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        z.write(source,"benchmark_sources/aircoder_evaluation.py")
        for name in ("air_official_pack","air_official_eval","air_official_assets","air_official_cross_input","air_study","air_trial_runner","air_reachable_calls","air_adapt_calls","air_member_calls","air_member_policy","air_output_policy","air_dual_summary","air_selected_harness"):
            z.write(ROOT/(name+".py"),"code/"+name+".py")
        for p in [R/"air_dual_protocol_scores.json",R/"air_two_benchmark_trials.json",R/"canonical_benchmark_parity.json",R/"air_run_manifest.json",R/"air_missing_fallback_predictions.jsonl",R/"larger_panel_ids.json"]:
            z.write(p,p.name)
        for folder,names in [(T,["pilot_scores.json","development_scores.json","selection.json","full_scores.json","full_labels.jsonl","full_upstream/cceval_full.jsonl","full_upstream/repoapi_full.jsonl"]),
                            (O,["pilot_scores.json","dev_scores.json","selection.json","full_scores.json","full_labels.jsonl","repoapi_predictions.jsonl","cceval_predictions.jsonl","official_cross_rg1_blind.jsonl.gz","repocoder_original.zip"])]:
            for name in names:z.write(folder/name,folder.name+"/"+name)
        for p in sorted(O.glob("*_*.jsonl.gz")):
            if p.name.startswith(("cceval_","repoapi_")):z.write(p,"official_prompts/"+p.name,compress_type=zipfile.ZIP_STORED)
        for name in ("air_official_previous","air_official_rival","air_official_continue","air_paper_priority","air_prefix_gain"):
            z.write(ROOT/(name+".py"),"code/"+name+".py")
        for name in ("comparison.json","dev_comparison.json","query_budget_audit.json"):
            src=O/"air_rival"/name
            if src.exists():z.write(src,"same_budget_aircoder/"+name)
        for name in ("air_table1_qwen7b_metrics.json","air_paper_cursor_diagnostic.json"):
            if (R/name).is_file():z.write(R/name,name)
        if (T/"prefix_gain_dev.json").exists():z.write(T/"prefix_gain_dev.json","paper_prefix_gain_dev.json")
        for p in (O/"previous_context").glob("*.jsonl.gz"):z.write(p,"previous_context/"+p.name,compress_type=zipfile.ZIP_STORED)
        z.write(T/"full_replay.jsonl.gz","paper_prompts/full_replay.jsonl.gz",compress_type=zipfile.ZIP_STORED)
        for protocol in ("paper","official"):
            p=R/("air_selected_"+protocol+".jsonl.gz");z.write(p,p.name,compress_type=zipfile.ZIP_STORED)
        for p in (R/"air_benchmark_sources").glob("*.py"):z.write(p,"benchmark_sources/"+p.name)
    with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
    tmp.replace(path)
def verify_paper_bundle(path):
    from air_bundle import SCORER_SHA
    from air_score import score,source
    assert hashlib.sha256(source.read_bytes()).hexdigest()==SCORER_SHA
    verified={}
    with zipfile.ZipFile(path) as z:
        assert hashlib.sha256(z.read("benchmark_sources/aircoder_evaluation.py")).hexdigest()==SCORER_SHA
        results=json.loads(z.read("air_dual_protocol_scores.json"))["aircoder_8k"]
        panels=json.loads(z.read("larger_panel_ids.json"))
        fallback=[json.loads(line) for line in z.read("air_missing_fallback_predictions.jsonl").splitlines()]
        with z.open("air_method_trials/full_labels.jsonl") as f:
            labels=[json.loads(line) for line in f]
        for tag,summary in results.items():
            examples={r["metadata"]["task_id"]:r for r in dataset(tag)}
            rows=[dict(r) for r in labels if r["tag"]==tag]
            with z.open("air_method_trials/full_upstream/"+tag+"_full.jsonl") as f:
                raw={(r["id"],r["arm"]):r["text"] for r in map(json.loads,f)}
            for r in rows:
                if r["policy"]=="raw":assert r["text"]==raw.pop((r["id"],r["arm"]))
                assert int(score(examples[r["id"]]["groundtruth"],r["text"]))==r["paper"]
            assert not raw
            if tag=="cceval":
                for r in fallback:
                    assert r["execution"]=="upstream" and r["output_tokens"]<=48
                    em=int(score(examples[r["id"]]["groundtruth"],r["text"]))
                    for key in (summary["method"],summary["baseline"]):
                        rows.append(dict(id=r["id"],repo=r["repo"],arm=key,paper=em))
            primary={}
            absolute_interval=None
            development=set(panels[tag]["dev"])
            dev_repos={r["repo"] for r in rows if r["id"] in development}
            other_repos={r["id"] for r in rows if r["repo"] not in dev_repos}
            outside={}
            for ctrl in [summary]+([summary["same_output_policy"]] if "same_output_policy" in summary else []):
                pair_score=pair(rows,summary["method"],ctrl["baseline"],"paper",set(examples))
                for key in ("n","correct","baseline_correct","wins","losses","gain_pp"):
                    assert pair_score[key]==ctrl["subsets"]["full"][key]
                primary[ctrl["baseline"]]={k:pair_score[k] for k in ("n","correct","baseline_correct","wins","losses","gain_pp")}
                outside[ctrl["baseline"]]=pair(rows,summary["method"],ctrl["baseline"],"paper",other_repos)
                if absolute_interval is None:
                    absolute_interval=cluster_interval([(n,correct) for n,_,correct in pair_score["repo_counts"].values()])
            verified[tag]=dict(scored_labels=sum(r["tag"]==tag for r in labels),shared_fallback=len(fallback) if tag=="cceval" else 0,
                               paired=primary,method_em_repo_ci95=absolute_interval,outside_development_repos=outside)
    return dict(scorer_sha256=SCORER_SHA,benchmarks=verified)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--bundle",type=Path);p.add_argument("--verify-paper",type=Path);p.add_argument("--result",type=Path);a=p.parse_args()
    if a.bundle:bundle(a.bundle)
    elif a.verify_paper:
        result=verify_paper_bundle(a.verify_paper)
        print(json.dumps(result),flush=True)
        if a.result:a.result.write_text(json.dumps(result,indent=2),encoding="utf8")
    else:build()
