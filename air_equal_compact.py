"""Replace compact evidence with the original ranked source under each candidate's exact prefix and token length."""
import argparse
import gzip
import json
import pickle
from transformers import AutoTokenizer
from air_chunks import ROOT

def run(split,tag):
    tok=AutoTokenizer.from_pretrained(ROOT/"assets/Qwen2.5-Coder-7B")
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    fim=tok.convert_tokens_to_ids("<|fim_prefix|>");sep=tok.convert_tokens_to_ids("<|file_sep|>")
    out=ROOT/f"results/air_equal_compact_{tag}_{split}.jsonl.gz"
    if out.exists():return
    with gzip.open(ROOT/f"results/air_compact/{tag}_{split}_inputs.jsonl.gz","rt") as f:
        compact={r["id"]:r for r in map(json.loads,f)}
    temp=out.with_suffix(".tmp");n=0
    with gzip.open(temp,"wt",compresslevel=2) as output:
        for path in sorted((ROOT/"results/air_rank_official").glob(f"{tag}_{split}_*.jsonl.gz")):
            with gzip.open(path,"rt") as f:rows=list(map(json.loads,f))
            repo=rows[0]["repo"]
            with (ROOT/"cache/slices/Qwen2.5-Coder-7B-slice_size800"/(repo+".pkl")).open("rb") as f:chunks=pickle.load(f)
            for row in rows:
                src=compact[row["id"]]["arms"];joint=enc(src["compact_fim_joint"]["text"])
                identity=joint.index(sep);cursor=joint.index(fim)
                last=max(j for j in range(cursor) if joint[j]==sep)
                room=last-identity;spare=room;blocks=[]
                for index in row["ranked"]:
                    s=chunks[index];base=[sep]+enc(s["metadata"]["file"]+"\n")+s["input_ids"]+enc("\n")
                    if not blocks and len(row["ranked"])>1:
                        take=min(spare,max(1,round(room*.64)))
                    else:take=spare
                    part=base[:take];blocks.append(part);spare-=len(part)
                    if not spare:break
                # Visible ordinary baseline text covers separators if all ten excerpts are very short.
                padding=enc(row["arms"]["air"])[:spare]
                ids=joint[:identity]+padding+[i for b in reversed(blocks) for i in b]+joint[last:]
                original=enc(src["compact_fim_air"]["text"])
                if len(original)==len(joint) and original[last:]==joint[last:]:ids=original
                assert len(ids)==len(joint)==src["compact_fim_joint"]["n"]
                output.write(json.dumps(dict(id=row["id"],repo=repo,n=len(ids),ids=ids),separators=(",",":"))+"\n");n+=1
    assert n==len(compact);temp.replace(out);print("identical local prefix and total length",tag,n)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split");p.add_argument("tag");args=p.parse_args();run(args.split,args.tag)
