"""Package prefix-only baseline and repository-aware prompts for every official item."""
import argparse
import gzip
import json
import time
from transformers import AutoTokenizer
from api_context import catalog
from anchor import find
from pack_prompts import add_examples
from full_prepare import root_for
from prepare import ASSETS

def make(tok,row,tag):
    inline=tag=="cceval"
    files=row.pop("files")
    left=row["left"]
    if not inline and left.split("\n")[-1].strip():
        left=left.rstrip("\n")+"\n"
    head,names=catalog(row,files,False) if inline else ("",[])
    uses=add_examples(row,files,head,names,False) if head else ""
    near,copy=find(row,files,inline)
    mirrors="\n".join("# "+path+"\n"+"\n".join("# "+v for v in snippet.splitlines()) for path,snippet in near[:2])
    enc=lambda text:tok.encode(text,add_special_tokens=False)
    original=enc(row["context"][:15360])[:1536]
    path=enc("\n\n# file path: "+row["path"]+"\n\n"); local=enc(left)
    prefix,suffix,middle=[tok.convert_tokens_to_ids("<|fim_"+n+"|>") for n in ("prefix","suffix","middle")]
    # A constant synthetic newline reveals no code after the cursor.
    end=enc("\n")
    def form(cross):
        space=max(1,2038-len(cross)-len(path)-len(end)-3)
        return [prefix]+cross+path+local[-space:]+[suffix]+end+[middle]
    def augmented(extra,limit):
        if not extra:return original[:limit]
        # Match the frozen pilot's tokenizer and retrieval-prefix truncation.
        return enc((extra+"\n\n"+row["context"])[:limit*10])[:limit]
    prompts={"baseline":form(original)}
    if inline:
        prompts["signatures_uses"]=form(augmented(uses,1536)) if uses else prompts["baseline"]
    # Preserve space for local arguments whenever there is enough local code to benefit.
    evidence="\n\n".join(s for s in (uses,mirrors) if s)
    limit=min(1536,max(512,2038-len(path)-3-len(end)-min(len(local),1400)))
    prompts["budget_only"]=form(original[:limit])
    prompts["anchor"]=form(augmented(evidence,limit)) if evidence else prompts["budget_only"]
    # Direct reuse is only applicable when unchanged previous lines anchor a distinct continuation.
    copy=tok.decode(enc(copy)[:64],clean_up_tokenization_spaces=False) if copy else ""
    return {"id":row["id"],"repo":row["repo"],"prompts":prompts,"copy":copy,"anchor_found":bool(near)}

def main(tag):
    tok=AutoTokenizer.from_pretrained(ASSETS/"Qwen2.5-Coder-1.5B")
    nr=42 if tag=="cceval" else 25
    root=root_for(tag);root.mkdir(exist_ok=True)
    for i in range(nr):
        dst=root/f"prompts_{i:03}.jsonl.gz"
        if dst.exists():continue
        src=root/f"features_{i:03}.jsonl.gz"
        while not src.exists():time.sleep(2)
        temp=dst.with_suffix(".tmp")
        with gzip.open(src,"rt",encoding="utf8") as f,gzip.open(temp,"wt",encoding="utf8",compresslevel=5) as out:
            count=0
            for line in f:
                r=make(tok,json.loads(line),tag);out.write(json.dumps(r,separators=(",",":"))+"\n");count+=1
        temp.replace(dst)
        print(tag,"prompts",i,count,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag",choices=["cceval","repoapi"]);main(p.parse_args().tag)

