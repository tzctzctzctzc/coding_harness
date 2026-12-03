"""Pack token-identical inputs for local Transformers and the remote open inference backend."""
import argparse
import gzip
import json
import re
from collections import defaultdict
from transformers import AutoTokenizer
from prepare import RESULTS, ASSETS, load_jsonl
from api_context import catalog, terms
from generate import encode_prompt

def native_context(tok, row, side):
    blocks=[]
    for chunk in row["context"].split("\n\n"):
        lines=chunk.splitlines()
        if len(lines)<3 or not lines[0].startswith("# file path: "):continue
        path=lines[0][len("# file path: "):]
        body="\n".join(l[2:] if l.startswith("# ") else l for l in lines[2:])
        blocks.append("<|file_sep|>"+path+"\n"+body+"\n")
    enc=lambda t:tok.encode(t,add_special_tokens=False)
    cross=enc("<|repo_name|>"+row["repo"]+"\n"+"".join(blocks))[:1536]
    filename=enc("<|file_sep|>"+row["path"]+"\n")
    end=enc(row["right"][:4000])[:256] if side=="fim" else []
    marker=lambda s:tok.convert_tokens_to_ids("<|fim_"+s+"|>")
    head=[marker("prefix")] if side=="fim" else []
    tail=[marker("suffix")]+end+[marker("middle")] if side=="fim" else []
    left=enc(row["left"])[-max(1,2038-len(cross)-len(filename)-len(head)-len(tail)):]
    return head+cross+filename+left+tail

def surrogate(left):
    line=left.split("\n")[-1]
    indent=re.match(r"\s*",line).group()
    match=re.match(r"\s*([a-zA-Z_]\w*)\s*=\s*[^=]",line)
    if match:
        return "\n"+indent+"return "+match[1]+"\n"
    return "\n"

def place_evidence(tok, row, evidence, at_tail):
    enc=lambda text:tok.encode(text,add_special_tokens=False)
    block=enc(evidence+"\n\n")[:256] if evidence else []
    cross=enc(row["context"][:15360])[:1536-len(block)]
    path=enc("\n\n# file path: "+row["path"]+"\n\n")
    nl=enc("\n")
    left=enc(row["left"])[-max(1,2038-len(block)-len(cross)-len(path)-len(nl)-3):]
    marker=lambda s:tok.convert_tokens_to_ids("<|fim_"+s+"|>")
    before=[] if at_tail else block
    after=block if at_tail else []
    return [marker("prefix")]+before+cross+path+left+[marker("suffix")]+nl+after+[marker("middle")]

def add_examples(row, files, heading, names, use_right, contextual=True):
    if not names:
        return heading
    intent = terms("\n".join(row["left"].splitlines()[-4:]))
    if use_right:
        intent |= terms("\n".join(row["right"].splitlines()[:4]))
    best = {}
    rank = {name:i for i,name in enumerate(dict.fromkeys(names[:25]))}
    if not rank:
        return heading
    pat = re.compile(r"\.\s*("+"|".join(map(re.escape,rank))+r")\s*\(")
    for obj in files:
        lines = obj["text"].splitlines()
        for i,line in enumerate(lines):
            if len(line)>200 or line.lstrip().startswith(("#","def ","async def ")):continue
            for match in pat.finditer(line):
                name = match.group(1)
                # Hide the method under comparison when estimating context similarity.
                near = " ".join(lines[max(0,i-1):i]+[line[:match.start(1)]])
                if use_right:
                    near += " " + " ".join(lines[i+1:i+3])
                feat = terms(near)
                score = .12/(rank[name]+1)
                if contextual:score += len(intent&feat)/max(1,len(intent|feat))
                if name not in best or score>best[name][0]:
                    best[name] = score, line.strip()
    uses = [line for _,line in sorted(best.values(),reverse=True)[:6]]
    return ("# Repository call examples\n"+"\n".join("# "+x for x in uses)+"\n"+heading) if uses else heading

def main(tag, modes, limit, pack):
    rows=load_jsonl(RESULTS/(tag+"_inputs.jsonl"))[:limit]
    maps={r["id"]:r["files"] for r in load_jsonl(RESULTS/(tag+"_files.jsonl"))}
    tok=AutoTokenizer.from_pretrained(ASSETS/"Qwen2.5-Coder-1.5B")
    dest=RESULTS/(tag+"_"+pack+".jsonl.gz")
    with gzip.open(dest,"wt",encoding="utf8",compresslevel=5) as f:
        for row in rows:
            packed={}
            for side in ("left","fim"):
                required=[m for m in modes if m.split("_")[0]==side]
                if not required:continue
                fs=maps[row["id"]]
                head,names=catalog(row,fs,side=="fim")
                for mode in required:
                    entry=dict(row)
                    extra=""
                    if mode.endswith("_api"):extra=head
                    elif mode.endswith(("_uses","_flat")):extra=add_examples(row,fs,head,names,side=="fim",contextual=not mode.endswith("_flat"))
                    elif mode.endswith("_scope"):
                        from scope_calls import propose
                        extra=add_examples(row,fs,head,names,side=="fim")
                        calls=propose(row,fs,names)
                        if calls:extra="# Calls using variables in this scope\n"+"\n".join("# "+c for c in calls)+"\n"+extra
                    if extra:entry["context"]=extra+"\n\n"+row["context"]
                    if mode.startswith(("left_front","left_tail")):
                        packed[mode]=place_evidence(tok,row,extra,mode.startswith("left_tail"))
                    elif mode.endswith("_native"):
                        packed[mode]=native_context(tok,entry,side)
                    elif mode.startswith(("left_empty","left_newline","left_bridge")):
                        entry["right"]=surrogate(entry["left"]) if mode.startswith("left_bridge") else "\n" if mode.startswith("left_newline") else ""
                        packed[mode]=encode_prompt(tok,entry,"fim")
                    else:packed[mode]=encode_prompt(tok,entry,side)
            f.write(json.dumps({"id":row["id"],"repo":row["repo"],"prompts":packed},separators=(",",":"))+"\n")
    print("packed",tag,len(rows),dest.stat().st_size,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("--modes",default="left,left_api,left_uses,fim,fim_api,fim_uses");p.add_argument("--limit",type=int,default=9999);p.add_argument("--pack",default="prompts")
    a=p.parse_args();main(a.tag,a.modes.split(","),a.limit,a.pack)

