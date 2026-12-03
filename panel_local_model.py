"""Paired local GPU replication of the previously unresolved-receiver branch."""
import argparse
import gzip
import json
import time
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM,StoppingCriteria,StoppingCriteriaList
from prepare import ASSETS,RESULTS

def run(split):
    d=RESULTS/"larger_panels";path=ASSETS/"Qwen2.5-Coder-1.5B"
    with gzip.open(d/f"cceval_{split}_protocol.jsonl.gz","rt") as f:new={r["id"]:r["prompts"]["protocol"] for r in map(json.loads,f)}
    with gzip.open(d/f"cceval_{split}.jsonl.gz","rt") as f:rows=[r for r in map(json.loads,f) if r["id"] in new]
    tok=AutoTokenizer.from_pretrained(path);model=AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.float16).eval().cuda()
    stop={tok.convert_tokens_to_ids(s) for s in ["<|fim_prefix|>","<|fim_middle|>","<|fim_suffix|>","<|fim_pad|>","<|file_sep|>","<|repo_name|>","<|endoftext|>","<|im_end|>"]}
    nl=torch.zeros(model.config.vocab_size,dtype=torch.bool,device="cuda")
    nl[[i for s,i in tok.get_vocab().items() if "Ċ" in s]]=True
    class FirstLine(StoppingCriteria):
        def __call__(self,ids,scores,**kwargs):return nl[ids[:,-1]]
    entries=[(r["id"],m,p) for r in rows for m,p in [("baseline",r["prompts"]["baseline"]),("protocol",new[r["id"]])]]
    entries.sort(key=lambda x:len(x[2]));answers={r["id"]:{} for r in rows};start=time.monotonic()
    with torch.inference_mode():
        for i in range(0,len(entries),5):
            batch=entries[i:i+5];w=max(len(ids) for _,_,ids in batch)
            masks=torch.tensor([[0]*(w-len(p))+[1]*len(p) for _,_,p in batch],device="cuda")
            ids=torch.tensor([[tok.pad_token_id]*(w-len(p))+p for _,_,p in batch],device="cuda")
            gen=model.generate(ids,attention_mask=masks,do_sample=False,max_new_tokens=64,eos_token_id=sorted(stop),
                               pad_token_id=tok.pad_token_id,stopping_criteria=StoppingCriteriaList([FirstLine()]))[:,w:].tolist()
            for (tid,mode,_),s in zip(batch,gen):
                end=next((j for j,x in enumerate(s) if x in stop),len(s))
                answers[tid][mode]=tok.decode(s[:end],clean_up_tokenization_spaces=False).split("\n",1)[0]
    dest=RESULTS/f"panel_cceval_{split}_1p5_paired_protocol.jsonl"
    with dest.open("w") as f:
        for r in rows:f.write(json.dumps(dict(id=r["id"],repo=r["repo"],predictions=answers[r["id"]]))+"\n")
    print(len(rows),round(time.monotonic()-start),"seconds",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split");run(p.parse_args().split)

