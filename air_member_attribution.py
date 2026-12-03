"""Attribute paired EM changes to the first member or the rest of the completion."""
from collections import Counter,defaultdict
import gzip
import json
import re
from zipfile import ZipFile

from air_compare import cluster_interval
from air_early_source import cross_outputs
from air_multimodel_table1 import references,rows,write_json
from air_score import score
from air_table1 import RESULTS,read


def member(s):
    match=re.match(r"\s*([A-Za-z_]\w*)",s)
    return match[1] if match else None


def matched_rows(model):
    if model=="Qwen2.5-Coder-7B":
        with ZipFile(RESULTS/"air_table1_cursor_control.zip") as z:
            return {r["id"]:r for r in map(json.loads,z.open("paired_predictions.jsonl")) if r["arm"]=="native_air"}
    return {r["id"]:r for r in rows(RESULTS/"air_cross_matched_backbones"/model/"predictions.jsonl")}


def export_selected(model,gated,expected):
    refs=references("cceval")
    source=cross_outputs(model)
    retrieved=matched_rows(model)
    gate_model="Qwen2.5-Coder-3B" if model=="Qwen2.5-Coder-7B" else model
    gates=read(f"air_cross_matched_backbones/{gate_model}/hint_gate.json")
    assert set(gates)==set(source)==set(refs)
    dest=RESULTS/"air_cross_matched_backbones"/model/"selected_predictions.jsonl.gz"
    temp=dest.with_suffix(".tmp")
    correct=0
    with temp.open("wb") as raw,gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0) as out:
        for i in sorted(refs):
            use_source=not gated or gates[i]["hint"]
            a=source[i];b=retrieved.get(i,a)
            r=a if use_source else b
            tokens=r.get("generated_tokens",r.get("output_tokens"))
            assert 0<=tokens<=48 and r["input_tokens"]==a["input_tokens"]<=8000
            h=r.get("sha256",r.get("prompt_sha256"))
            assert h and r["repo"]==refs[i]["metadata"]["repository"]
            row=dict(id=i,repo=r["repo"],text=r["text"],prompt_sha256=h,
                     auxiliary_hint=gates[i]["hint"],input_tokens=r["input_tokens"],output_tokens=tokens)
            out.write((json.dumps(row,ensure_ascii=False)+"\n").encode("utf8"))
            correct+=score(refs[i]["groundtruth"],r["text"])
    assert abs(100*correct/len(refs)-expected)<1e-6
    temp.replace(dest)
    return dest


def run():
    refs=references("cceval")
    panels=read("larger_panel_ids.json")["cceval"]
    dev_repos={refs[i]["metadata"]["repository"] for i in panels["dev"]}
    types={r["id"]:{s["name"] for s in r["members"]} for r in rows(RESULTS/"air_static_full.jsonl")}
    checks=read("air_unified_table.json")["crosscodeeval_same_budget_and_cursor_controls"]
    output={}
    projects=defaultdict(lambda:[0,0,0])
    for model,control in checks.items():
        method=cross_outputs(model)
        gate_model="Qwen2.5-Coder-3B" if model=="Qwen2.5-Coder-7B" else model
        hints=read(f"air_cross_matched_backbones/{gate_model}/hint_gate.json")
        before=matched_rows(model)
        if model=="Qwen2.5-Coder-7B":
            ids=list(refs)
        else:
            folder=RESULTS/"air_cross_matched_backbones"/model
            if (folder/"full.json").is_file():
                control=read(f"air_cross_matched_backbones/{model}/full.json")
                ids=list(refs)
            else:
                ids=panels["confirm"]
        groups=defaultdict(Counter)
        for i in ids:
            r=refs[i];target=r["groundtruth"]
            prediction=method[i]["text"]
            original=before.get(i,method[i])["text"]
            def state(s):
                if score(target,s): return "exact"
                if member(target) is not None and member(s)==member(target): return "right_member"
                return "wrong_member"
            a,b=state(original),state(prediction)
            selected=b if hints[i]["hint"] else a
            project=projects[r["metadata"]["repository"]]
            project[0]+=1
            project[1]+=int(b=="exact")-int(a=="exact")
            project[2]+=int(selected=="exact")-int(a=="exact")
            keys=["all","resolved_type" if types.get(i) else "unresolved_type",
                  "gold_in_declarations" if member(target) in types.get(i,set()) else "gold_outside_declarations"]
            if r["metadata"]["repository"] not in dev_repos: keys.append("outside_development_repos")
            for k in keys:
                cnt=groups[k]
                cnt[a+"_to_"+b]+=1
                cnt.update(n=1,before_em=int(a=="exact"),after_em=int(b=="exact"),
                           before_member=int(a!="wrong_member"),after_member=int(b!="wrong_member"),
                           gated_em_net=int(selected=="exact")-int(a=="exact"),
                           gated_member_net=int(selected!="wrong_member")-int(a!="wrong_member"))
        for group in groups.values():
            group["em_net"]=group["after_em"]-group["before_em"]
            group["member_net"]=group["after_member"]-group["before_member"]
        assert abs(groups["all"]["em_net"]*100/len(ids)-control["gain_pp"])<0.00011
        output[model]=dict(groups)
        print(model,{k:(v["n"],v["em_net"],v["member_net"]) for k,v in groups.items()},flush=True)
    write_json(RESULTS/"air_member_attribution.json",output)
    return output,projects


def full_summary():
    result,projects=run()
    assert len(result)==4 and all(groups["all"]["n"]==2665 for groups in result.values())
    totals={name:{key:sum(groups[name][key] for groups in result.values()) for key in
                  ("n","em_net","member_net","gated_em_net","gated_member_net")}
            for name in ("all","gold_in_declarations","gold_outside_declarations","outside_development_repos")}
    totals["all"]["paired_repo_ci95"]=cluster_interval([(n,a) for n,a,b in projects.values()])
    totals["all"]["gated_vs_retrieval_repo_ci95"]=cluster_interval([(n,b) for n,a,b in projects.values()])
    totals["all"]["gated_vs_always_source_repo_ci95"]=cluster_interval([(n,b-a) for n,a,b in projects.values()])
    return totals


if __name__=="__main__": run()
