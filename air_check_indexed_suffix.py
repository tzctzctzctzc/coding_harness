"""Check indexed suggestions against the archived full-corpus scan for both token budgets."""
from collections import Counter, defaultdict
from hashlib import sha256
from time import perf_counter
from zipfile import ZipFile

from air_call_suffix import Request, SourceIndex, lex
from air_chunks import STAGE
from air_multimodel_table1 import references, rows, write_json
from air_output_policy import variants
from air_repo_open_call_budget import open_call
from air_stop_attribution import baseline
from air_table1 import RESULTS, read
from air_verify_multimodel_table1 import load_definitions


def check():
    original=read("air_call_suffix_full.json")
    refs=references("repoapi")
    defs=load_definitions()
    corpus=STAGE/"air_repoeval_official.zip"
    groups=defaultdict(list)
    for model,modes in original.items():
        for mode,detail in modes.items():
            records=baseline(model) if mode=="fixed" else {r["id"]:r for r in rows(
                RESULTS/"air_repo_streaming_budget"/model/"predictions.jsonl")}
            expected={r["id"]:r["prediction"] for r in detail["edits"]}
            assert set(records)==set(refs)
            for i,r in records.items():
                meta=refs[i]["metadata"]
                repo,path=meta["repository"],meta["file"]
                left=refs[i]["prompt"]
                draft=variants(r["text"],left,path,defs[repo],"",None)["repo_call"]
                cap=48 if mode=="fixed" else 96
                if r.get("generated_tokens",r.get("emitted_tokens"))==cap and open_call(draft):
                    words=[t[0] for t in lex(draft)]
                    if len(words)>=8:
                        groups[repo].append((i,Request(path,draft,words,0,Counter(),{}),expected.get(i)))
                        continue
                assert i not in expected
    count=Counter()
    seconds=[]
    with ZipFile(corpus) as archive:
        for repo,queries in groups.items():
            index=SourceIndex(dict(path=p.split("/",1)[1],text=archive.read(p).decode("utf8",errors="replace"))
                              for p in archive.namelist() if p.startswith(repo+"/") and p.endswith(".py")
                              and not p.endswith("/config_batch_dict.py"))
            for i,request,expected in queries:
                begin=perf_counter()
                index.query(request,refs[i]["prompt"])
                seconds.append(perf_counter()-begin)
                result=next(iter(request.endings)) if len(request.endings)==1 else None
                assert result==expected
                count.update(lookups=1,identical_suggestions=int(result is not None))
    write_json(RESULTS/"air_source_index_parity.json",dict(
        inputs=len(refs)*2*len(original),counts=count,archive_sha256=sha256(corpus.read_bytes()).hexdigest(),
        mean_lookup_ms=1000*sum(seconds)/len(seconds),p95_lookup_ms=1000*sorted(seconds)[int(.95*len(seconds))]))
    print(count,flush=True)


if __name__=="__main__": check()
