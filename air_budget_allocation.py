"""Allocate identical numbers of extra decoding slots using only the observed 48-token prefix."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from statistics import mean
from zipfile import ZipFile

from air_call_suffix import Request,SourceIndex,lex
from air_chunks import STAGE
from air_compare import cluster_interval
from air_multimodel_table1 import references,rows,write_json
from air_output_policy import variants
from air_repo_open_call_budget import open_call
from air_score import score
from air_table1 import RESULTS,read
from air_verify_multimodel_table1 import load_definitions
from air_verify_same_cap import fixed48,hashes


def first_statement_open(text):
    # Same statement boundary, using raw characters, including those in strings and comments.
    parens=others=0
    for line in text.lstrip().splitlines():
        parens+=line.count("(")-line.count(")")
        others+=line.count("[")+line.count("{")-line.count("]")-line.count("}")
        if parens+others<=0:
            return False
    return parens>0


def run(model):
    short=fixed48(model)
    long={r["sha256"]:r for r in rows(RESULTS/"air_same_cap96"/model/"predictions.jsonl")}
    selected=hashes(model)
    data=references("repoapi")
    defs=load_definitions()
    model_rows=[]
    with ZipFile(STAGE/"air_repoeval_official.zip") as z:
        for repo in defs:
            index=SourceIndex(dict(path=p.split("/",1)[1],text=z.read(p).decode("utf8",errors="replace"))
                              for p in z.namelist() if p.startswith(repo+"/") and p.endswith(".py")
                              and not p.endswith("/config_batch_dict.py"))
            for i,ref in data.items():
                if ref["metadata"]["repository"]!=repo: continue
                k=selected[i]["selected"];path=ref["metadata"]["file"];left=ref["prompt"]
                entry=dict(id=i,repo=repo)
                for cap,r in ((48,short[k]),(96,long[k])):
                    original=variants(r["text"],left,path,defs[repo],"",None)["repo_call"]
                    text=original
                    can_extend=r["tokens"]==cap and open_call(original)
                    if can_extend:
                        words=[w[0] for w in lex(original)]
                        if len(words)>=8:
                            req=Request(path,original,words,0,Counter(),{})
                            index.query(req,left)
                            if len(req.endings)==1: text=next(iter(req.endings))
                    entry[cap]=dict(raw=score(ref["groundtruth"],original),source=score(ref["groundtruth"],text),
                                    tokens=r["tokens"])
                    if cap==48:
                        entry.update(eligible=r["tokens"]==48,unclosed=can_extend,
                                     tail_length=len(original.rstrip().rsplit("\n",1)[-1]),
                                     literal_open_paren=original.count("(")>original.count(")"),
                                     first_statement_open=first_statement_open(original),
                                     unmatched=sum(max(0,original.count(a)-original.count(b))
                                                   for a,b in (("(",")"),("[","]"),("{","}"))))
                model_rows.append(entry)
    assert len({r["id"] for r in model_rows})==len(data)==1600
    groups=defaultdict(list)
    for r in model_rows: groups[r["repo"]].append(r)
    for _,group in groups.items():
        eligible=[r for r in group if r["eligible"]]
        k=sum(r["unclosed"] for r in eligible)
        ranked=sorted(eligible,key=lambda r:(-r["tail_length"],sha256(r["id"].encode()).digest()))
        longest={r["id"] for r in ranked[:k]}
        brackets={r["id"] for r in sorted(ranked,key=lambda x:-x["unmatched"])[:k]}
        parens={r["id"] for r in sorted(ranked,key=lambda x:-int(x["literal_open_paren"]))[:k]}
        first={r["id"] for r in sorted(ranked,key=lambda x:-int(x["first_statement_open"]))[:k]}
        for r in group:
            r["policies"]=dict(fixed48=0,uniform_expected=k/len(eligible) if r["eligible"] else 0,
                               longest_line=int(r["id"] in longest),bracket_count=int(r["id"] in brackets),
                               literal_open_paren=int(r["id"] in parens),
                               first_statement_open=int(r["id"] in first),
                               open_call=int(r["unclosed"]),fixed96=1)
    by_policy={}
    for policy in model_rows[0]["policies"]:
        result={}
        for metric in ("raw","source","tokens"):
            def value(r,p): return r[48][metric]+r["policies"][p]*(r[96][metric]-r[48][metric])
            scale=1 if metric=="tokens" else 100
            result[metric]=scale*mean(value(r,policy) for r in model_rows)
            if metric=="source" and policy in ("uniform_expected","longest_line","bracket_count","literal_open_paren","first_statement_open"):
                paired={repo:(len(g),sum(value(r,"open_call")-value(r,policy) for r in g)) for repo,g in groups.items()}
                result["open_minus_policy_by_repo"]=paired
                result["open_minus_policy_repo_ci95"]=cluster_interval(list(paired.values()))
        result["reserved_extensions"]=sum(r["policies"][policy] for r in model_rows)
        if policy!="uniform_expected":
            result["assignments_different_from_open"]=sum(r["policies"][policy]!=r["policies"]["open_call"] for r in model_rows)
        by_policy[policy]=result
    assert abs(by_policy["uniform_expected"]["reserved_extensions"]-by_policy["open_call"]["reserved_extensions"])<1e-6
    assert all(by_policy["open_call"]["reserved_extensions"]==by_policy[arm]["reserved_extensions"]
               for arm in ("longest_line","bracket_count","literal_open_paren","first_statement_open"))
    dev=set(read("larger_panel_ids.json")["repoapi"]["dev"])
    dev_repos={r["repo"] for r in model_rows if r["id"] in dev}
    outside=[r for r in model_rows if r["repo"] not in dev_repos]
    check={p:100*mean(r[48]["source"]+r["policies"][p]*(r[96]["source"]-r[48]["source"]) for r in outside)
           for p in by_policy}
    write_json(RESULTS/"air_same_cap96"/model/"budget_allocation.json",dict(n=1600,policies=by_policy,
        outside_development_repositories=dict(n=len(outside),source_em=check),
        protocol="Shared archived fixed-48/96 generations, no early stop; random assignment expectation conditional on the number eligible and extended in each repository."))
    print(model,[(m,round(v["source"],3),round(v["tokens"],2)) for m,v in by_policy.items()],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("model");run(p.parse_args().model)
