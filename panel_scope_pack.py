"""Pack a code-like API stub and recover bindings lost to local-prefix truncation."""
import argparse
import gzip
import json
import re
from collections import defaultdict
from transformers import AutoTokenizer
from api_context import catalog,terms,bindings
from pack_prompts import add_examples
from prepare import RESULTS,ASSETS
from full_prepare import root_for

def stub(head):
    owners=defaultdict(list)
    for line in head.splitlines():
        if " | " not in line:continue
        owner,decl=line.removeprefix("# ").split(" | ",1)
        if not owner.isidentifier():continue
        if decl.startswith(("def ","async def ")):
            decl=decl.partition(" #")[0].rstrip()
            if decl.endswith(":"):decl+=" ..."
            elif not decl.endswith("..."):decl+=" ..."
        elif decl.isidentifier():decl+=" = ..."
        else:continue
        owners[owner].append("    "+decl)
    return "\n".join("class "+owner+":\n"+"\n".join(ds) for owner,ds in owners.items())
def early(left,local_text):
    if len(left)<=len(local_text):return ""
    lines=left[:len(left)-len(local_text)].splitlines()
    nearby=left.splitlines()[-7:];active=terms("\n".join(nearby));receiver,_,_=bindings(left)
    leaf=receiver.split(".")[-1];selected=[]
    for i,s in enumerate(lines):
        st=s.strip()
        if len(st)>200 or not st or st.startswith("#"):continue
        defining=bool(re.match(r"(?:from |import |(?:async )?def |class |(?:self\.)?[A-Za-z_]\w*\s*[:=])",st))
        if not defining:continue
        lex=terms(st);score=len(active&lex)/max(1,len(lex))**.5+(2 if leaf and leaf in st else 0)
        if score>0:selected.append((score+i/max(1,len(lines))*.2,i,st))
    top=sorted(sorted(selected,reverse=True)[:9],key=lambda x:x[1])
    return "\n".join("# "+s for _,_,s in top)
def main(split):
    d=RESULTS/"larger_panels";tok=AutoTokenizer.from_pretrained(ASSETS/"Qwen2.5-Coder-1.5B")
    with gzip.open(d/f"cceval_{split}.jsonl.gz","rt") as f:packed={r["id"]:r for r in map(json.loads,f)}
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    dest=d/f"cceval_{split}_scope.jsonl.gz";n=0
    with gzip.open(dest,"wt") as out:
        for file in sorted(root_for("cceval").glob("features_*.jsonl.gz")):
            with gzip.open(file,"rt",encoding="utf8") as f:
                for r in map(json.loads,f):
                    tid=r["id"]
                    if tid not in packed:continue
                    p=packed[tid]["prompts"];old=p["baseline"]
                    if old==p["signatures_uses"]:continue
                    head,names=catalog(r,r["files"],False)
                    defs=stub(head)
                    if not defs:continue
                    examples=add_examples(r,r["files"],head,names,False)
                    examples=examples.replace(head,"").strip() if head in examples else examples.partition(head)[0].strip()
                    defs=enc(defs+"\n")[:440];examples=enc(examples+"\n")[:210] if examples else []
                    local=enc(r["left"]);path=enc("\n\n# file path: "+r["path"]+"\n\n")
                    remain=2038-len(path)-4
                    cross=defs+examples
                    # Retrieve broad context only after reserving space for the current function.
                    top=enc(r["context"][:6500])[:max(0,min(520,remain-len(cross)-min(1060,len(local))))]
                    avail=remain-len(cross)-len(top)
                    expanded=early(r["left"],tok.decode(local[-avail:],clean_up_tokenization_spaces=False))
                    hist=enc(expanded+"\n")[:120] if expanded else []
                    ids=old[:1]+top+cross+hist+path+local[-(avail-len(hist)):]+old[-3:]
                    if len(ids)>2038:raise ValueError(tid)
                    out.write(json.dumps(dict(id=tid,repo=r["repo"],prompts=dict(scope_stub=ids)))+"\n");n+=1
    print("explicit repository stub",n,len(packed),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split");main(p.parse_args().split)

