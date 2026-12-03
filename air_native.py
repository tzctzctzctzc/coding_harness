"""Compare full-budget native prompts with and without source windows from the receiver's defining files."""
import argparse
from collections import defaultdict
from functools import lru_cache
import gzip
import json
import pickle
import re
from air_chunks import ROOT,CACHE,dataset
from api_context import terms
from transformers import AutoTokenizer

def source_windows(raw,left,active,members):
    paths=defaultdict(list)
    for m in members:paths[m["file"]].append(m)
    funcs=re.findall(r"^\s*(?:async\s+)?def\s+(\w+)",left,re.M)
    query=terms("\n".join(left.splitlines()[-9:])+" "+(funcs[-1] if funcs else ""))
    choices=[]
    for file,group in paths.items():
        source=left if file==active else raw.get(file,"")
        lines=source.splitlines()
        if not lines:continue
        windows=[]
        for m in group:
            pos=m["line"]-1
            if not 0<=pos<len(lines):continue
            nearest=terms("\n".join(lines[max(pos-2,0):pos+4]))
            score=1.6*len(terms(m["name"])&query)+len(nearest&query)/max(1,len(query))
            windows.append((score,pos))
        if not windows:continue
        # Keep original source and line ordering when definitions share a window.
        if len(lines)<=95:
            choices.append((max(x[0] for x in windows)+.2,file,"\n".join(lines)))
            continue
        used=set()
        for value,pos in sorted(windows,key=lambda x:(-x[0],x[1])):
            if pos in used:continue
            lo=max(0,pos-7);hi=min(len(lines),pos+19);used.update(range(lo,hi))
            choices.append((value,file,"\n".join(lines[lo:hi])))
    return [(file,code) for _,file,code in sorted(choices,key=lambda x:(-x[0],x[1]))[:12]]

def run(split):
    from air_witness import source
    tok=AutoTokenizer.from_pretrained(ROOT/"assets/Qwen2.5-Coder-7B")
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    marker=lambda s:tok.convert_tokens_to_ids("<|"+s+"|>")
    dataset_rows={r["metadata"]["task_id"]:r for r in dataset("cceval")}
    static={r["id"]:r["members"] for r in map(json.loads,(ROOT/f"results/air_static_{split}.jsonl").read_text().splitlines())}
    rank=ROOT/"results/air_rank_official"
    dest=ROOT/f"results/air_native_cceval_{split}.jsonl.gz"
    if dest.exists():return
    tmp=dest.with_suffix(".tmp");count=0
    def section(file,body):
        return [marker("file_sep")]+enc(file+"\n")+body+enc("\n")
    with gzip.open(tmp,"wt",compresslevel=2) as output:
        for path in sorted(rank.glob(f"cceval_{split}_*.jsonl.gz")):
            with gzip.open(path,"rt") as f:rows=[json.loads(l) for l in f]
            repo=rows[0]["repo"];raw={f["path"]:f["text"] for f in source(repo,"cceval")}
            with (ROOT/"cache/slices/Qwen2.5-Coder-7B-slice_size800"/(repo+".pkl")).open("rb") as f:slices=pickle.load(f)
            for item in rows:
                tid=item["id"];r=dataset_rows[tid];left=r["prompt"];file=r["metadata"]["file"];n=item["meta"]["tokens"]["air"]
                head=[marker("repo_name")]+enc(repo+"\n")
                localhead=[marker("file_sep")]+enc(file+"\n")+[marker("fim_prefix")]
                end=[marker("fim_suffix"),marker("fim_middle")]
                visible=enc(left)[-min(2200,max(1,(n-len(head)-len(localhead)-len(end))*2//3)):]
                local=localhead+visible+end
                room=n-len(head)-len(local)
                if room<0:raise ValueError(("input too short",tid,n))
                chunks=[slices[i] for i in item["ranked"]]
                base=[section(s["metadata"]["file"],s["input_ids"]) for s in chunks]
                split_mark="\n'''\n# "+file+"\n";ext=item["arms"]["joint"].rsplit(split_mark,1)[0]
                extra=ext.rsplit("# Repository context\n",1)[1] if "# Repository context\n" in ext else ""
                extra_ids=section("Repository context",enc(extra)[:360]) if extra else []
                actual=source_windows(raw,left,file,static.get(tid,[]))
                real=[]
                for name,body in actual:
                    if len(real)>=min(2000,room//2):break
                    real+=section(name,enc(body)[:650])
                def assemble(additions):
                    additions=additions[:min(room,2400)]
                    rest=room-len(additions)
                    kept=[]
                    for block in base:
                        if not rest:break
                        part=block[:rest];kept.append(part);rest-=len(part)
                    # When original source is short, preserve exact length using
                    # the original baseline prompt's available, already visible text.
                    more=enc(item["arms"]["air"])[:rest] if rest else []
                    cross=more+[t for b in reversed(kept) for t in b]+additions
                    ids=head+cross+local
                    assert len(ids)==n
                    return ids
                arms={"native_air":assemble([]),"native_joint":assemble(extra_ids),"source_native":assemble(real[:min(1900,room//2)]+extra_ids)}
                output.write(json.dumps(dict(id=tid,repo=repo,arms=arms,n=n,static_sources=len(actual)),separators=(",",":"))+"\n")
                count+=1
    panel=json.loads((ROOT/"results/larger_panel_ids.json").read_text())["cceval"]
    selected=set(panel.get(split,dataset_rows))
    expected=sum((CACHE/(dataset_rows[i]["metadata"]["repository"]+".pkl.gz")).exists() for i in selected)
    if count!=expected:raise ValueError(("incomplete native panel",count,expected))
    tmp.replace(dest);print("native equal-length panel",count,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split");run(p.parse_args().split)
