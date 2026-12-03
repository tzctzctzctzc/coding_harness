"""Re-score the 96-token comparison, applying the same source expansion to all three arms."""
import argparse
from collections import Counter, defaultdict
import json
from statistics import mean
from zipfile import ZipFile

from air_call_suffix import Request, inspect_file, lex
from air_chunks import STAGE
from air_compare import cluster_interval
from air_early_source import model_tokenizer
from air_multimodel_table1 import references, rows, write_json
from air_output_policy import official, variants
from air_repo_open_call_budget import open_call
from air_table1 import RESULTS, UPSTREAM, read, scorer
from air_weights import digest
from air_verify_multimodel_table1 import load_definitions


def hashes(model):
    if model=="Qwen2.5-Coder-7B":
        fname="air_dual_evidence.zip"
        entry="air_method_trials/full_upstream/repoapi_full.jsonl"
        names={"air":"air","long_local_native":"selected"}
    else:
        fname="air_table1_v1_evidence.zip"
        entry=f"results/air_multimodel_table1/{model}/predictions.jsonl"
        names={"air":"air","harness":"selected"}
    result=defaultdict(dict)
    with ZipFile(RESULTS/fname) as z,z.open(entry) as f:
        for r in map(json.loads,f):
            if r.get("tag","repoapi")=="repoapi" and r["arm"] in names:
                result[r["id"]][names[r["arm"]]]=r["sha256"]
    if model in ("deepseek-coder-1.3b-base","starcoder2-3b"):
        for arms in result.values():
            arms["selected"]=arms["air"]
    return result


def fixed48(model):
    qwen=model=="Qwen2.5-Coder-7B"
    archive="air_dual_evidence.zip" if qwen else "air_table1_v1_evidence.zip"
    entry="air_method_trials/full_upstream/repoapi_full.jsonl" if qwen else f"results/air_multimodel_table1/{model}/predictions.jsonl"
    with ZipFile(RESULTS/archive) as z,z.open(entry) as f:
        return {r["sha256"]:dict(text=r["text"],tokens=r["generated_tokens"])
                for r in map(json.loads,f) if r.get("tag","repoapi")=="repoapi"}


def verify(model,phase,cap=96):
    folder=RESULTS/f"air_same_cap{cap}"/model
    folder.mkdir(exist_ok=True,parents=True)
    report=read(folder/(phase+".json")) if cap==96 else None
    data=references("repoapi")
    ids={"development":"dev","confirmation":"confirm"}
    ids=read("larger_panel_ids.json")["repoapi"][ids[phase]] if phase in ids else list(data)
    assert len(set(ids))==len(ids) and (report is None or len(ids)==report["n"])
    fixed={r["sha256"]:r for r in rows(folder/"predictions.jsonl")} if cap==96 else fixed48(model)
    streaming={r["id"]:r for r in rows(RESULTS/"air_repo_streaming_budget"/model/"predictions.jsonl")}
    keys=hashes(model)
    known=load_definitions()
    candidates={}
    originals={}
    groups=defaultdict(lambda:defaultdict(list))
    local=defaultdict(lambda:defaultdict(list))
    requests={}
    token=model_tokenizer(model)
    output_counts=defaultdict(list)
    arms=("air","selected","online") if cap==96 else ("air","selected")
    for i in ids:
        ref=data[i]
        m=ref["metadata"]
        assert keys[i]["selected"]==streaming[i]["prompt_sha256"]
        for arm in arms:
            rec=streaming[i] if arm=="online" else fixed[keys[i][arm]]
            n=rec.get("tokens",rec.get("emitted_tokens"))
            assert 0<n<=cap
            output_counts[arm].append(n)
            raw=rec["text"]
            draft=variants(raw,ref["prompt"],m["file"],known[m["repository"]],"",None)["repo_call"]
            originals[arm,i]=raw
            candidates[arm,i]=draft
            if n<cap or not open_call(draft):
                continue
            tokens=[t[0] for t in lex(draft)]
            if len(tokens)<8:
                continue
            req=Request(m["file"],draft,tokens,0,Counter(),{})
            requests[arm,i]=req
            key=tuple(tokens[-4:-1])
            groups[m["repository"]][key].append(req)
            local[i][key].append(req)
    with ZipFile(STAGE/"air_repoeval_official.zip") as z:
        for path in z.namelist():
            if path.endswith(".py") and not path.endswith("/config_batch_dict.py"):
                repo,file=path.split("/",1)
                if repo in groups:
                    inspect_file(z.read(path).decode("utf8",errors="replace"),file,groups[repo])
        for i,queries in local.items():
            ref=data[i]
            inspect_file(ref["prompt"],ref["metadata"]["file"],queries,True)
        updated={}
        for k,req in requests.items():
            if len(req.endings)!=1:
                continue
            text=next(iter(req.endings))
            proof=req.evidence[text]
            i=k[1]
            m=data[i]["metadata"]
            if proof["local"]:
                assert proof["file"]==m["file"]
                source=data[i]["prompt"]
            else:
                assert proof["file"]!=m["file"]
                source=z.read(m["repository"]+"/"+proof["file"]).decode("utf8",errors="replace")
            start=req.draft.strip()
            assert text.startswith(start) and source[proof["offset"]:].startswith(text[len(start):])
            updated[k]=text
    metric=scorer(read("air_run_manifest.json")["author_sources"]["evaluation.py"])
    strict=official()
    values=defaultdict(dict)
    def evaluate(gold,text):
        return (metric["compute_EM"](gold,text),metric["compute_ES"](gold,text),
                *metric["compute_identifier_match"](text,gold),strict(gold,[text],1))
    for (arm,i),draft in candidates.items():
        txt=updated.get((arm,i),draft)
        bounded=txt if (arm,i) not in updated or len(token.encode(txt,add_special_tokens=False).ids)<=cap else draft
        encoded=token.encode(bounded,add_special_tokens=False).ids
        if len(encoded)>cap:
            bounded=token.decode(encoded[:cap],skip_special_tokens=False)
            assert len(token.encode(bounded,add_special_tokens=False).ids)<=cap
        for post,suggestion in (("raw",originals[arm,i]),("extract",draft),("source",txt),("bounded",bounded)):
            values[arm+"_"+post][i]=evaluate(data[i]["groundtruth"],suggestion)
    summaries={k:dict(zip((*UPSTREAM,"official_EM"),[100*mean(col) for col in zip(*v.values())]))
               for k,v in values.items()}
    for k,v in (report["scores"] if report else {}).items():
        assert all(abs(summaries[k][name]-v[name])<1e-6 for name in UPSTREAM)
    target="online" if cap==96 else "selected"
    prior_source=read("air_call_suffix_full.json")[model]["online" if cap==96 else "fixed"]["edits"]
    assert {r["id"]:r["prediction"] for r in prior_source if r["id"] in set(ids)}=={
        i:t for (arm,i),t in updated.items() if arm==target}
    comparisons={}
    for control in ("air_raw","air_extract","air_source","selected_extract","selected_source"):
        groups=defaultdict(lambda:[0,0])
        wins=losses=0
        for i in ids:
            a=values[control][i][0]
            b=values[target+"_source"][i][0]
            g=groups[data[i]["metadata"]["repository"]]
            g[0]+=1
            g[1]+=b-a
            wins+=b>a
            losses+=b<a
        comparisons[control]=dict(wins=wins,losses=losses,gain=100*(wins-losses)/len(ids),
                                  repo_ci95=cluster_interval(list(groups.values())))
    checked=dict(n=len(ids),phase=phase,model_output_cap=cap,scoring_sha256=read("air_run_manifest.json")["author_sources"]["evaluation.py"],
                 metrics=summaries,
                 average_emitted_tokens={k:mean(v) for k,v in output_counts.items()},
                 returned_suggestions_over_cap={arm:sum(
                     1 for (a,i),v in updated.items() if a==arm and len(token.encode(v,add_special_tokens=False).ids)>cap)
                     for arm in arms})
    checked[target+"_source_vs"]=comparisons
    if cap==96:
        checked["recorded_predictions_sha256"]=digest(folder/"predictions.jsonl")
    write_json(folder/(phase+"_checked.json"),checked)
    print(model,phase,[(k,round(v["EM"],3)) for k,v in summaries.items() if k.endswith("source") or k.endswith("extract")],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("phase",choices=["development","confirmation","full"])
    p.add_argument("--cap",type=int,choices=[48,96],default=96)
    a=p.parse_args()
    verify(a.model,a.phase,a.cap)
