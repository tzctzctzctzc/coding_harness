"""Withhold extra definition windows when the visible repository yields no independent API hint."""
import argparse
import json
from zipfile import ZipFile

from air_compare import cluster_interval
from air_multimodel_table1 import FIM,OUTPUT,references,rows,write_json
from air_repo_layout_iteration import QWEN_7B,weights
from air_table1 import RESULTS,UPSTREAM,read,scorer


def has_auxiliary_hint(model,tok,ids):
    family="Qwen2.5-Coder-3B" if model==QWEN_7B else model
    prefix=tok.token_to_id(FIM[family][0])
    pos=len(ids)-1-ids[::-1].index(prefix)
    external=tok.decode(ids[:pos],skip_special_tokens=False)
    return any(m in external for m in ("<|file_sep|>Repository context\n","<file_sep>Repository context\n","# Repository context\n"))


def hints(model):
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(weights(model)/"tokenizer.json"))
    gates={}
    for r in rows(OUTPUT/model/"cceval_inputs.jsonl.gz"):
        prompt=r["prompts"]["harness"]
        seen=False
        if not r["fallback"]:
            ids=prompt["prompt"]["prompt_token_ids"]
            seen=has_auxiliary_hint(model,tok,ids)
        gates[r["id"]]=dict(hint=seen,sha256=prompt["sha256"])
    assert len(gates)==2665
    write_json(RESULTS/"air_cross_matched_backbones"/model/"hint_gate.json",gates)
    print(model,len(gates),sum(x["hint"] for x in gates.values()),flush=True)


def evaluate(model,phase,publisher=False):
    from air_early_source import cross_outputs
    refs=references("cceval")
    panels=read("larger_panel_ids.json")["cceval"]
    dev_repos={refs[i]["metadata"]["repository"] for i in panels["dev"]}
    new=cross_outputs(model)
    gate_model="Qwen2.5-Coder-3B" if model==QWEN_7B else model
    gates=read(f"air_cross_matched_backbones/{gate_model}/hint_gate.json")
    if model==QWEN_7B:
        with ZipFile(RESULTS/"air_table1_cursor_control.zip") as z:
            old={r["id"]:r["text"] for r in map(json.loads,z.open("paired_predictions.jsonl")) if r["arm"]=="native_air"}
    else:
        folder=RESULTS/"air_cross_matched_backbones"/model
        assert (folder/(phase+".json")).is_file()
        old={r["id"]:r["text"] for r in rows(folder/"predictions.jsonl")}
    ids=list(refs) if phase=="full" else panels["confirm"]
    if publisher:
        from concurrent.futures import ThreadPoolExecutor
        from air_publisher_cross_table import process_batch
        inputs=[(i,old.get(i,new[i]["text"]),new[i]["text"]) for i in ids]
        batches=[inputs[j:j+256] for j in range(0,len(inputs),256)]
        with ThreadPoolExecutor(max_workers=3) as workers:
            scored={i:(a,b) for batch in workers.map(process_batch,batches) for i,a,b in batch}
        assert set(scored)==set(ids)
        base=sum(a for a,b in scored.values())
        always=sum(b for a,b in scored.values())
        caught=sum(scored[i][int(gates[i]["hint"])] for i in ids)
        if phase=="full": assert always==read("air_publisher_cross_table.json")[model]["full"]["our_correct"]
        summaries={}
        for key,choose in (("always",lambda i:1),("gated",lambda i:int(gates[i]["hint"]))):
            grouped={}
            for i,(a,b) in scored.items():
                g=grouped.setdefault(refs[i]["metadata"]["repository"],[0,0])
                g[0]+=1;g[1]+=scored[i][choose(i)]-a
            summaries[key]=cluster_interval(list(grouped.values()))
        result=dict(n=len(ids),native_em=100*base/len(ids),always_em=100*always/len(ids),
                    gated_em=100*caught/len(ids),gain_vs_native_repo_ci95=summaries)
        out=RESULTS/"air_cross_matched_backbones"/model
        out.mkdir(exist_ok=True,parents=True)
        write_json(out/(phase+"_original_scorer.json"),result)
        print(model,result,flush=True)
        return
    metric=scorer(read("air_run_manifest.json")["author_sources"]["evaluation.py"])
    labels={}
    missing=set(read("air_source_validation.json")["missing_tasks"])
    for i in ids:
        if i not in missing:
            assert gates[i]["sha256"]==new[i].get("sha256",new[i].get("prompt_sha256"))
        before=old.get(i,new[i]["text"]);after=new[i]["text"]
        gold=refs[i]["groundtruth"]
        def score(t):
            return (metric["compute_EM"](gold,t),metric["compute_ES"](gold,t),*metric["compute_identifier_match"](t,gold))
        labels[i]=(score(before),score(after),score(after if gates[i]["hint"] else before))
    def report(subset):
        metrics=[{m:100*sum(labels[i][j][k] for i in subset)/len(subset) for k,m in enumerate(UPSTREAM)} for j in range(3)]
        pairs={}
        for j,mode in enumerate(("native_air","always_source")):
            groups={}
            wins=losses=0
            for i in subset:
                g=groups.setdefault(refs[i]["metadata"]["repository"],[0,0])
                delta=labels[i][2][0]-labels[i][j][0]
                g[0]+=1;g[1]+=delta;wins+=delta>0;losses+=delta<0
            pairs[mode]=dict(wins=wins,losses=losses,gain=100*(wins-losses)/len(subset),repo_ci95=cluster_interval(list(groups.values())))
        return dict(n=len(subset),metrics=dict(zip(("native_air","always_source","gated"),metrics)),comparison=pairs)
    result={phase:report(ids),"outside_development_repos":report([i for i in ids if refs[i]["metadata"]["repository"] not in dev_repos])}
    folder=RESULTS/"air_cross_matched_backbones"/model;folder.mkdir(parents=True,exist_ok=True)
    write_json(folder/(phase+"_hint_gate.json"),result)
    print(model,phase,result[phase]["comparison"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("prepare","score"));p.add_argument("model")
    p.add_argument("--phase",default="full",choices=("full","confirmation"))
    p.add_argument("--publisher",action="store_true")
    a=p.parse_args()
    if a.action=="prepare":hints(a.model)
    else:evaluate(a.model,a.phase,a.publisher)
