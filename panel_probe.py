"""Select a context layout by replaying a visible earlier API use as a masked proxy task."""
import argparse
import gzip
import json
import re
from transformers import AutoTokenizer
from anchor import find
from api_context import bindings,catalog
from pack_prompts import add_examples
from full_prepare import root_for
from prepare import ASSETS,RESULTS,load_jsonl
CALL=re.compile(r"(?P<recv>[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\.(?P<member>[A-Za-z_]\w*)\s*\(")
WORDS=re.compile(r"[A-Za-z_]\w*")
def replay_rows(r):
    before=r["left"].split("\n")[:-1];receiver=bindings(r["left"])[0];found=[]
    for i in range(len(before)-1,max(-1,len(before)-75),-1):
        s=before[i]
        if s.lstrip().startswith("#") or len(s)>260:continue
        for m in CALL.finditer(s):
            same=int(m["recv"]==receiver)
            if not same and receiver and m["recv"].split(".")[-1]!=receiver.split(".")[-1]:continue
            cut=m.start("member");part="\n".join(before[:i]+[s[:cut]])
            names=set(WORDS.findall(s[m.end():].split(")",1)[0]))-{"self","True","False","None"}
            found.append((same,i,part,m["member"],names))
        if len(found)>=2:break
    return sorted(found,reverse=True,key=lambda x:(x[0],x[1]))[:2]
def support(tok,r,left,member,args):
    pr=dict(r,left=left);fs=pr["files"]
    head,names=catalog(pr,fs,False)
    uses=add_examples(pr,fs,head,names,False) if head else ""
    mirrors,_=find(pr,fs,True)
    snippets="\n".join("# "+p+"\n"+"\n".join("# "+l for l in s.splitlines()) for p,s in mirrors[:2])
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    q=enc(left);path=enc("\n\n# file path: "+r["path"]+"\n\n")
    limit=min(1536,max(512,2038-len(path)-4-min(len(q),1400)))
    def score(evidence,n):
        cross=enc((evidence+"\n\n"+r["context"] if evidence else r["context"])[:n*10])[:n]
        local=q[-max(1,2038-len(path)-len(cross)-4):]
        ctext=tok.decode(cross,clean_up_tokenization_spaces=False);ltext=tok.decode(local,clean_up_tokenization_spaces=False)
        cc=set(WORDS.findall(ctext));lc=set(WORDS.findall(ltext))
        mem=2.*int(member in cc)+.5*int(member in lc)
        coverage=(sum(1. if a in lc else .5 if a in cc else 0 for a in args)/len(args)) if args else 0.
        return mem+coverage
    return score(uses,1536),score("\n\n".join(x for x in (uses,snippets) if x),limit)
def main(split):
    d=RESULTS;raw=load_jsonl(d/f"panel_cceval_{split}_baseline_signatures_uses.jsonl")
    aux={r["id"]:r["predictions"] for r in load_jsonl(d/f"panel_cceval_{split}_anchor_budget_only.jsonl")}
    source={r["id"]:r for r in raw};tok=AutoTokenizer.from_pretrained(ASSETS/"Qwen2.5-Coder-1.5B")
    changes=0;eligible=0
    for f in sorted(root_for("cceval").glob("features_*.jsonl.gz")):
        with gzip.open(f,"rt",encoding="utf8") as stream:
            for r in map(json.loads,stream):
                tid=r["id"]
                if tid not in source:continue
                p=source[tid]["predictions"];alt=p["signatures_uses"];anchor=aux[tid]["anchor"];p["anchor"]=anchor;p["proxy_routed"]=anchor
                if alt==anchor:continue
                proxies=replay_rows(r);eligible+=bool(proxies)
                dif=[a-b for a,b in (support(tok,r,l,m,n) for _,_,l,m,n in proxies)]
                if dif and sum(dif)/len(dif)>.3:p["proxy_routed"]=alt;changes+=1
    dest=d/f"panel_cceval_{split}_proxy.jsonl"
    with dest.open("w") as f:
        for r in raw:f.write(json.dumps(r)+"\n")
    print("eligible",eligible,"changed",changes,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split");main(p.parse_args().split)

