"""Use Qwen repository delimiters to put retrieved files outside the target file's FIM region."""
import argparse
import gzip
import json
import re
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from prepare import ASSETS, RESULTS
from full_prepare import paths,root_for


def external(text):
    blocks = []
    matches = list(re.finditer(r"(?m)^# file path: (.+)\n# lines: [^\n]*\n",text))
    if not matches:
        return "<|file_sep|>retrieval_notes.py\n" + text + "\n" if text else ""
    notes = text[:matches[0].start()].rstrip()
    if notes:
        blocks.append("<|file_sep|>retrieval_notes.py\n" + notes + "\n")
    for j,m in enumerate(matches):
        end = matches[j+1].start() if j+1 < len(matches) else len(text)
        fragment = text[m.end():end].rstrip()
        body = "\n".join(s[2:] if s.startswith("# ") else s for s in fragment.splitlines())
        blocks.append("<|file_sep|>"+m[1]+"\n"+body+"\n")
    return "".join(blocks)


def run(tag, split):
    tok=AutoTokenizer.from_pretrained(ASSETS/"Qwen2.5-Coder-1.5B")
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    d=RESULTS/"larger_panels"
    if split in ("replication384","full") and tag=="cceval":
        eligible=set(json.loads((RESULTS/"crosscode_new_method_replication_ids.json").read_text())["ids"]) if split=="replication384" else None
        rows=[]
        for source in sorted(root_for(tag).glob("prompts_*.jsonl.gz")):
            with gzip.open(source,"rt") as stream:
                rows.extend(r for r in map(json.loads,stream) if eligible is None or r["id"] in eligible)
        if len(rows)!=(384 if eligible is not None else 2665):raise ValueError("incomplete prompt set")
    else:
        with gzip.open(d/f"{tag}_{split}.jsonl.gz","rt") as stream:
            rows=list(map(json.loads,stream))
    target_paths={}
    for src in paths(tag)[1]:
        for row in pq.read_table(src,columns=["task_id","path"]).to_pylist():
            target_paths[row["task_id"]]=row["path"]
    dest=d/f"{tag}_{split}_native.jsonl.gz"
    with gzip.open(dest,"wt") as out:
        for row in rows:
            path=target_paths[row["id"]]
            sep=enc("\n\n# file path: "+path+"\n\n")
            target=enc("<|file_sep|>"+path+"\n<|fim_prefix|>")
            header=enc("<|repo_name|>"+row["repo"]+"\n")
            modes={}
            for view,original in (("native_broad","budget_only"),("native_evidence","anchor")):
                base=row["prompts"][original]
                pos=next(i for i in range(len(base)-len(sep),0,-1) if base[i:i+len(sep)]==sep)
                tail=base[pos+len(sep):]
                cross=tok.decode(base[1:pos],clean_up_tokenization_spaces=False)
                allowance=2038-len(header)-len(target)-len(tail)
                context=enc(external(cross))[:max(0,allowance)]
                modes[view]=header+context+target+tail
                if len(modes[view])>2038:raise ValueError(row["id"])
            out.write(json.dumps(dict(id=row["id"],repo=row["repo"],prompts=modes),separators=(",",":"))+"\n")
    print(tag,split,len(rows),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("split");a=p.parse_args();run(a.tag,a.split)

