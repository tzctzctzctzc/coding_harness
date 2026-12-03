"""Verify single-generation, strict 48-token scores for the whole-statement Qwen prompt."""
import argparse
from collections import Counter,defaultdict
from statistics import mean
from zipfile import ZipFile

from air_call_suffix import Request,SourceIndex,lex
from air_chunks import STAGE
from air_compare import cluster_interval
from air_early_source import model_tokenizer
from air_multimodel_table1 import references,rows,write_json
from air_output_policy import official,variants
from air_repo_open_call_budget import open_call
from air_stop_attribution import baseline
from air_table1 import RESULTS,UPSTREAM,scorer,read
from air_verify_multimodel_table1 import load_definitions


def verify(model,phase):
    folder=RESULTS/"air_empty_suffix"/model
    report=read(f"air_empty_suffix/{model}/{phase}.json")
    refs=references("repoapi")
    panels=read("larger_panel_ids.json")["repoapi"]
    split={"development":"dev","confirmation":"confirm"}
    ids=list(refs) if phase=="full" else panels[split[phase]]
    one=baseline(model)
    two={r["id"]:r for r in rows(RESULTS/"air_repo_layout_iteration"/model/"predictions.jsonl") if r["arm"]=="plain"}
    if (folder/"predictions.jsonl").is_file():
        for r in rows(folder/"predictions.jsonl"):
            assert r["paired_sha256"]==one[r["id"]]["sha256"] and r["id"] not in two
            two[r["id"]]=r
    assert len(ids)==report["n"] and set(ids)<=set(two)
    tok=model_tokenizer(model)
    metrics=scorer(read("air_run_manifest.json")["author_sources"]["evaluation.py"])
    strict=official()
    defs=load_definitions()
    labels=defaultdict(dict)
    with ZipFile(STAGE/"air_repoeval_official.zip") as z:
        for repo in {refs[i]["metadata"]["repository"] for i in ids}:
            index=SourceIndex(dict(path=p.split("/",1)[1],text=z.read(p).decode("utf8",errors="replace"))
                for p in z.namelist() if p.startswith(repo+"/") and p.endswith(".py") and not p.endswith("/config_batch_dict.py"))
            for i in ids:
                ref=refs[i];m=ref["metadata"];left=ref["prompt"]
                if m["repository"]!=repo:continue
                assert 0<two[i]["input_tokens"]==one[i]["input_tokens"]-3<=7997
                for arm,r in (("fim",one[i]),("plain",two[i])):
                    n=r.get("generated_tokens",r.get("output_tokens"))
                    assert 0<n<=48
                    draft=variants(r["text"],left,m["file"],defs[repo],"",None)["repo_call"]
                    restored=draft
                    if n==48 and open_call(draft):
                        words=[t[0] for t in lex(draft)]
                        if len(words)>=8:
                            req=Request(m["file"],draft,words,0,Counter(),{})
                            index.query(req,left)
                            if len(req.endings)==1:
                                suggestion=next(iter(req.endings))
                                if len(tok.encode(suggestion,add_special_tokens=False).ids)<=48:
                                    restored=suggestion
                    for t,text in (("raw",draft),("source",restored)):
                        encoded=tok.encode(text,add_special_tokens=False).ids
                        if len(encoded)>48:text=tok.decode(encoded[:48],skip_special_tokens=False)
                        assert len(tok.encode(text,add_special_tokens=False).ids)<=48
                        gold=ref["groundtruth"]
                        labels[arm+"_"+t][i]=(metrics["compute_EM"](gold,text),metrics["compute_ES"](gold,text),
                                             *metrics["compute_identifier_match"](text,gold),strict(gold,[text],1))
    result={}
    for label,v in labels.items():
        result[label]=dict(zip((*UPSTREAM,"original_scorer_EM"),[100*mean(col) for col in zip(*v.values())]))
    for arm in ("fim","plain"):
        assert abs(result[arm+"_raw"]["EM"]*len(ids)/100-report[arm])<1e-6
        assert abs(result[arm+"_raw"]["original_scorer_EM"]*len(ids)/100-report[arm+"_original_em"])<1e-6
    if phase=="full":
        base=read(f"air_same_cap48/{model}/full_checked.json")["metrics"]["selected_bounded"]
        assert all(abs(base[k]-result["fim_source"][k])<1e-6 for k in UPSTREAM)
    groups=defaultdict(lambda:[0,0])
    for i in ids:
        g=groups[refs[i]["metadata"]["repository"]];g[0]+=1;g[1]+=labels["plain_source"][i][0]-labels["fim_source"][i][0]
    write_json(folder/(phase+"_checked.json"),dict(n=len(ids),metrics=result,paired_ci95=cluster_interval(list(groups.values())),
              max_input=8000,max_generated=48,max_returned=48,model_calls=1))
    print(model,phase,[(s,round(v["EM"],3)) for s,v in result.items()],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("model");p.add_argument("phase",choices=("confirmation","development","full"))
    a=p.parse_args();verify(a.model,a.phase)
