"""Replay a conditional second prompt only when the first suggestion lacks a supported API call."""
import argparse
from collections import Counter,defaultdict
import gzip
import json
from statistics import mean
from zipfile import ZipFile

import numpy as np

from air_call_shape_rank import attributes,name,parse,count_calls,statement,visible_index
from air_call_validation import candidate_calls
from air_call_suffix import Request,SourceIndex,lex
from air_chunks import STAGE
from air_early_source import model_tokenizer
from air_multimodel_table1 import references,rows,write_json
from air_output_policy import DECL,official,variants
from air_repo_open_call_budget import open_call
from air_score import score
from air_table1 import RESULTS,read
from air_verify_multimodel_table1 import load_definitions


def two_views(model,alternative="original"):
    big=model=="Qwen2.5-Coder-7B"
    archive="air_dual_evidence.zip" if big else "air_table1_v1_evidence.zip"
    entry="air_method_trials/full_upstream/repoapi_full.jsonl" if big else f"results/air_multimodel_table1/{model}/predictions.jsonl"
    names=("long_local_native","air") if big else ("harness","air") if model=="Qwen2.5-Coder-3B" else ("air","harness")
    by_id=defaultdict(dict)
    with ZipFile(RESULTS/archive) as z,z.open(entry) as f:
        for r in map(json.loads,f):
            if r.get("tag","repoapi")=="repoapi" and r["arm"] in names:
                by_id[r["id"]][names.index(r["arm"])]=r
    assert len(by_id)==1600 and all(len(v)==2 for v in by_id.values())
    if alternative=="plain":
        options={r["id"]:r for r in rows(RESULTS/"air_repo_layout_iteration"/model/"predictions.jsonl") if r["arm"]=="plain"}
        for r in rows(RESULTS/"air_empty_suffix"/model/"predictions.jsonl"):
            assert r["paired_sha256"]==by_id[r["id"]][0]["sha256"]
            options[r["id"]]=r
        assert set(options)==set(by_id)
        for i,r in options.items():
            by_id[i][1]=dict(r,generated_tokens=r["output_tokens"])
    return by_id


def run(mode,model_filter=None,alternative="original"):
    refs=references("repoapi")
    defs=load_definitions()
    strict=official()
    same_cap=mode=="fixed96"
    coefs=np.array(read("air_call_shape_rank_two.json")["coefficients"])
    assert len(coefs)==14 and not np.any(coefs[1:3])
    dev=read("larger_panel_ids.json")["repoapi"]
    dev_repos={refs[i]["metadata"]["repository"] for i in dev["dev"]}
    pool,files=visible_index(set(defs))
    models=[model_filter] if model_filter else list(read("air_unified_table.json")["table"])
    pairs={m:two_views(m,alternative) for m in models}
    streams={m:{r["id"]:r for r in rows(RESULTS/"air_repo_streaming_budget"/m/"predictions.jsonl")} for m in models}
    if same_cap:
        static={m:{r["sha256"]:r for r in rows(RESULTS/"air_same_cap96"/m/"predictions.jsonl")} for m in models}
    tok={m:model_tokenizer(m) for m in models}
    records=defaultdict(list)
    deployed=defaultdict(list)
    source_applied=defaultdict(Counter)
    with ZipFile(STAGE/"air_repoeval_official.zip") as zipfile:
        for repo in defs:
            index=SourceIndex(dict(path=p.split("/",1)[1],text=zipfile.read(p).decode("utf8",errors="replace"))
                              for p in zipfile.namelist() if p.startswith(repo+"/") and p.endswith(".py")
                              and not p.endswith("/config_batch_dict.py"))
            for i,ref in refs.items():
                m=ref["metadata"]
                if m["repository"]!=repo:
                    continue
                path=m["file"];left=ref["prompt"]
                known={k for k,v in defs[repo].items() if v-{path}} | set(DECL.findall(left))
                local=count_calls(parse(left))
                denied=files.get((repo,path),Counter())
                def evidence(k): return pool[repo][k]-denied[k]+local[k]
                for model in models:
                    first,alt=pairs[model][i][0],pairs[model][i][1]
                    assert first["sha256"]==streams[model][i]["prompt_sha256"]
                    if same_cap:
                        first=static[model][first["sha256"]]
                    elif mode=="adaptive":
                        first=streams[model][i]
                    capped=mode=="fixed48"
                    candidates=[];features=[];spent=[];valid=[];supported=[]
                    for j,r in enumerate((first,alt)):
                        text=variants(r["text"],left,path,defs[repo],"",None)["repo_call"]
                        n=r.get("generated_tokens",r.get("emitted_tokens",r.get("tokens")))
                        cap=48 if mode.startswith("fixed48") or j==1 else 96
                        assert 0<n<=cap
                        if n==cap and open_call(text):
                            words=[t[0] for t in lex(text)]
                            if len(words)>=8:
                                q=Request(path,text,words,0,Counter(),{})
                                index.query(q,left)
                                if len(q.endings)==1:
                                    added=next(iter(q.endings))
                                    if not capped or len(tok[model].encode(added,add_special_tokens=False).ids)<=48:
                                        text=added
                                        source_applied[model][j]+=1
                        if capped:
                            encoded=tok[model].encode(text,add_special_tokens=False).ids
                            if len(encoded)>48: text=tok[model].decode(encoded[:48],skip_special_tokens=False)
                            assert len(tok[model].encode(text,add_special_tokens=False).ids)<=48
                        calls=statement(text)[3]
                        live_valid,live_names=candidate_calls(text)
                        assert live_valid==bool(calls)
                        valid.append(bool(calls))
                        supported.append(any(name(c.func) in known or evidence(name(c.func)) for c in calls))
                        assert supported[-1]==any(n in known or evidence(n) for n in live_names)
                        feat=[j==0,0,0]+attributes(text,evidence,left,known)
                        features.append(float(np.array(feat)@coefs))
                        candidates.append(text);spent.append(n)
                    ranked=features[1]>features[0]
                    for policy,gate,select in (
                            ("original",False,False),("rank_all",True,ranked),
                            ("rank_unparsed",not valid[0],ranked),
                            ("rank_unsupported",not supported[0],ranked),
                            ("source_unparsed",not valid[0],supported[1]),
                            ("source_unsupported",not supported[0],supported[1])):
                        alt_used=bool(gate and select)
                        picked=candidates[int(alt_used)]
                        records[model].append(dict(id=i,repo=repo,policy=policy,alternate=alt_used,requested=bool(gate),
                           em=score(ref["groundtruth"],picked),official_em=strict(ref["groundtruth"],[picked],1),
                           emitted=spent[0]+int(gate)*spent[1]))
                        if policy=="source_unparsed":
                            in_tokens=pairs[model][i][0]["input_tokens"]+int(gate)*alt["input_tokens"]
                            deployed[model].append(dict(**records[model][-1],text=picked,total_input_tokens=in_tokens,
                                primary_sha256=pairs[model][i][0]["sha256"],alternate_sha256=alt["sha256"]))
    table={}
    for model,rr in records.items():
        table[model]={}
        for phase,subset in (("development",set(dev["dev"])),("confirmation",set(dev["confirm"])),
                             ("outside_development_projects",{i for i,r in refs.items() if r["metadata"]["repository"] not in dev_repos}),
                             ("full",set(refs))):
            strata=defaultdict(list)
            for r in rr:
                if r["id"] in subset: strata[r["policy"]].append(r)
            base={r["id"]:r["em"] for r in strata["original"]}
            table[model][phase]={}
            for policy,v in strata.items():
                assert len(v)==len(subset)
                table[model][phase][policy]=dict(n=len(v),correct=sum(r["em"] for r in v),
                    official_correct=sum(r["official_em"] for r in v),extra_requests=sum(r["requested"] for r in v),
                    alternate_selected=sum(r["alternate"] for r in v),mean_emitted=mean(r["emitted"] for r in v),
                    wins=sum(r["em"]>base[r["id"]] for r in v),losses=sum(r["em"]<base[r["id"]] for r in v))
        key="full" if alternative=="original" else "development"
        print(mode,model,key,{k:v["correct"] for k,v in table[model][key].items()},flush=True)
    variant="" if alternative=="original" else "_"+alternative
    dest=RESULTS/f"air_call_fallback_{mode}{'_'+model_filter if model_filter else ''}{variant}.json"
    write_json(dest,dict(mode=mode,secondary_max_tokens=48,table=table))
    folder=RESULTS/"air_call_fallback"
    folder.mkdir(exist_ok=True)
    for model,details in deployed.items():
        assert len(details)==len({r["id"] for r in details})==1600
        with gzip.open(folder/f"{model}_{mode}{variant}.jsonl.gz","wt",encoding="utf8") as stream:
            for r in details: stream.write(json.dumps(r)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("fixed48","fixed48_source","adaptive","fixed96"))
    p.add_argument("--model",choices=tuple(read("air_unified_table.json")["table"]))
    p.add_argument("--alternative",choices=("original","plain"),default="original")
    a=p.parse_args()
    if a.alternative=="plain" and not (a.model or "").startswith("Qwen"):
        p.error("the empty-suffix comparison requires a verified Qwen checkpoint")
    run(a.mode,a.model,a.alternative)
