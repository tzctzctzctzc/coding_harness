"""Reconstruct every borrowed suffix from its source span and score all models."""
from collections import Counter, defaultdict
from functools import lru_cache
from statistics import mean
from zipfile import ZipFile

from tokenizers import Tokenizer

from air_chunks import STAGE
from air_compare import cluster_interval
from air_multimodel_table1 import references, rows, write_json
from air_output_policy import official, variants
from air_repo_open_call_budget import open_call
from air_stop_attribution import baseline
from air_table1 import RESULTS, UPSTREAM, read, scorer
from air_verify_multimodel_table1 import load_definitions


def run():
    source=read("air_call_suffix_full.json")
    current=read("air_unified_table.json")
    refs=references("repoapi")
    defs=load_definitions()
    metrics=scorer(read("air_run_manifest.json")["author_sources"]["evaluation.py"])
    strict=official()
    table={}
    with ZipFile(STAGE/"air_repoeval_official.zip") as z:
        @lru_cache(maxsize=48)
        def external(repo,file):
            return z.read(repo+"/"+file).decode("utf8",errors="replace")

        for model,runs in source.items():
            tokenfile={"starcoder2-3b":"air_starcoder2_3b_tokenizer.json",
                       "deepseek-coder-1.3b-base":"air_deepseek_13b_tokenizer.json"}.get(model,"air_qwen7b_exact_tokenizer.json")
            tok=Tokenizer.from_file(str(STAGE/tokenfile))
            enc=lambda text: tok.encode(text,add_special_tokens=False).ids
            table[model]={"cceval":current["table"][model]["cceval"],"repoapi":{}}
            for mode,detail in runs.items():
                cap=48 if mode=="fixed" else 96
                outputs=baseline(model) if mode=="fixed" else {r["id"]:r for r in rows(RESULTS/"air_repo_streaming_budget"/model/"predictions.jsonl")}
                edits={r["id"]:r for r in detail["edits"]}
                assert set(outputs)==set(refs) and len(edits)==len(detail["edits"])
                records=defaultdict(list)
                groups=defaultdict(lambda:[0,0])
                audit=Counter()
                for i,q in refs.items():
                    m=q["metadata"]
                    old=variants(outputs[i]["text"],q["prompt"],m["file"],defs[m["repository"]],"",None)["repo_call"]
                    candidate=bounded=old
                    if i in edits:
                        entry=edits[i]
                        candidate=entry["prediction"]
                        prefix=old.lstrip().rstrip()
                        assert open_call(old) and candidate.startswith(prefix)
                        extra=candidate[len(prefix):]
                        e=entry["evidence"]
                        if e["local"]:
                            assert e["file"]==m["file"]
                            visible=q["prompt"]
                        else:
                            assert e["file"]!=m["file"]
                            visible=external(m["repository"],e["file"])
                        assert visible[e["offset"]:].startswith(extra)
                        nt=len(enc(candidate))
                        audit["longer_than_model_cap"]+=int(nt>cap)
                        audit["from_visible_prefix" if e["local"] else "from_other_file"]+=1
                        audit["added_text_tokens"]+=len(enc(extra))
                        if nt<=cap:
                            bounded=candidate
                    for arm,text in (("prior",old),("source",candidate),("bounded",bounded)):
                        target=q["groundtruth"]
                        em=metrics["compute_EM"](target,text)
                        records[arm].append((em,metrics["compute_ES"](target,text),
                            *metrics["compute_identifier_match"](text,target),strict(target,[text],1)))
                    group=groups[m["repository"]]
                    group[0]+=1
                    group[1]+=records["source"][-1][0]-records["prior"][-1][0]
                scores={arm:dict(zip((*UPSTREAM,"official_EM"),[100*mean(col) for col in zip(*values)])) for arm,values in records.items()}
                assert abs(scores["source"]["EM"]*16-detail["summary"]["correct"])<1e-6
                table[model]["repoapi"][mode]=dict(n=len(outputs),metrics=scores,
                     output_audit=audit,repository_bootstrap_gain_ci95=cluster_interval(list(groups.values())),
                     published_reference=current["table"][model]["repoapi"]["published_reference"])
                print(model,mode,{k:round(v["EM"],3) for k,v in scores.items()},
                      round(scores["source"]["official_EM"]-scores["prior"]["official_EM"],3),audit)
    write_json(RESULTS/"air_source_completion_table.json",table)


if __name__=="__main__":
    run()
