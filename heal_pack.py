"""Move the cursor's final BPE piece into the generated span and optionally ground its extension in bound repository members."""
import argparse
import gzip
import json
from transformers import AutoTokenizer
from prepare import ASSETS,RESULTS,load_jsonl
from api_context import catalog
from generate import encode_prompt
from pack_prompts import add_examples

def healed(tok,row,kind,fs):
    side=kind.split("_")[0]
    actual=side=="fim"
    use_fim=actual or kind.startswith("left_stub")
    head,names=catalog(row,fs,actual)
    variant=dict(row)
    if not actual:variant["right"]="\n"
    if kind.endswith("_uses"):
        extra=add_examples(row,fs,head,names,actual)
        if extra:variant["context"]=extra+"\n\n"+row["context"]
    tokens=encode_prompt(tok,variant,"fim" if use_fim else "left")
    end=tokens.index(tok.convert_tokens_to_ids("<|fim_suffix|>")) if use_fim else len(tokens)
    rewind=tok.decode([tokens[end-1]],clean_up_tokenization_spaces=False)
    if not rewind or not row["left"].endswith(rewind):raise ValueError((row["id"],rewind))
    tokens=tokens[:end-1]+tokens[end:]
    names=list(dict.fromkeys(n for n in names if n.isascii() and n.isidentifier()))[:48]
    grammar="root ::= "+json.dumps(rewind)+" rest\nrest ::= [^\\n]* \"\\n\"?"
    if kind.endswith("_typed") and names:
        grammar="root ::= "+json.dumps(rewind)+" member tail\nmember ::= "+" | ".join(map(json.dumps,names))+"\ntail ::= ([^a-zA-Z0-9_\\n] [^\\n]*)? \"\\n\"?"
    return {"prompt":tokens,"rewind":rewind,"grammar":grammar}

def main(tag,modes):
    rows=load_jsonl(RESULTS/(tag+"_inputs.jsonl"))
    files={r["id"]:r["files"] for r in load_jsonl(RESULTS/(tag+"_files.jsonl"))}
    tok=AutoTokenizer.from_pretrained(ASSETS/"Qwen2.5-Coder-1.5B")
    path=RESULTS/(tag+"_heal.jsonl.gz")
    with gzip.open(path,"wt",compresslevel=5) as f:
        for row in rows:
            q={m:healed(tok,row,m,files[row["id"]]) for m in modes}
            f.write(json.dumps({"id":row["id"],"repo":row["repo"],"prompts":q},separators=(",",":"))+"\n")
    print("packed",len(rows),path.stat().st_size,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("--modes",default="left_heal,left_heal_typed,left_stub_heal,left_stub_heal_typed,fim_heal,fim_heal_typed")
    a=p.parse_args();main(a.tag,a.modes.split(","))

