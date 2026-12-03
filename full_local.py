"""Run a second full CrossCodeEval replication on the local spare GPU with open Transformers."""
import gzip
import json
import time
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer,StoppingCriteria,StoppingCriteriaList
from prepare import ASSETS
from full_prepare import root_for
from full_run import key

def main():
    tag="cceval";d=root_for(tag);path=ASSETS/"Qwen2.5-Coder-1.5B"
    tok=AutoTokenizer.from_pretrained(path,padding_side="left")
    model=AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.float16).cuda().eval()
    stop_ids={tok.convert_tokens_to_ids(s) for s in ["<|fim_prefix|>","<|fim_middle|>","<|fim_suffix|>","<|fim_pad|>","<|file_sep|>","<|repo_name|>","<|endoftext|>","<|im_end|>"]}
    # Byte-level BPE represents an ASCII newline by the GPT-2 byte alphabet's U+010A.
    newline=torch.zeros(model.config.vocab_size,dtype=torch.bool,device="cuda")
    newline[[i for token,i in tok.get_vocab().items() if "Ċ" in token]]=True
    class EndLine(StoppingCriteria):
        def __call__(self,ids,scores,**kw):return newline[ids[:,-1]]
    cache={};started=time.monotonic()
    for idx in range(42):
        dest=d/f"1.5B-HF_pred_{idx:03}.jsonl"
        if dest.exists():continue
        with gzip.open(d/f"prompts_{idx:03}.jsonl.gz","rt") as f:rows=list(map(json.loads,f))
        jobs={};mapping=[]
        for row in rows:
            keys={}
            for name in ("baseline","signatures_uses","anchor"):
                ids=row["prompts"][name];s=key(tag,ids);keys[name]=s
                if s not in cache:jobs.setdefault(s,ids)
            mapping.append(keys)
        order=sorted(jobs,key=lambda k:len(jobs[k]))
        with torch.inference_mode():
            for p in range(0,len(order),6):
                batch=order[p:p+6];width=max(len(jobs[k]) for k in batch)
                tokens=torch.tensor([[tok.pad_token_id]*(width-len(jobs[k]))+jobs[k] for k in batch],device="cuda")
                mask=torch.tensor([[0]*(width-len(jobs[k]))+[1]*len(jobs[k]) for k in batch],device="cuda")
                seq=model.generate(tokens,attention_mask=mask,max_new_tokens=64,pad_token_id=tok.pad_token_id,
                    eos_token_id=sorted(stop_ids),do_sample=False,stopping_criteria=StoppingCriteriaList([EndLine()]))
                for k,tokenrow in zip(batch,seq[:,width:].tolist()):
                    cut=next((i for i,v in enumerate(tokenrow) if v in stop_ids),len(tokenrow))
                    cache[k]=tok.decode(tokenrow[:cut],clean_up_tokenization_spaces=False).split("\n",1)[0]
        tmp=dest.with_suffix(".tmp")
        with tmp.open("w") as f:
            for row,modes in zip(rows,mapping):
                preds={m:cache[s] for m,s in modes.items()}
                preds["baseline_copy"]=row["copy"] or preds["baseline"];preds["anchor_copy"]=row["copy"] or preds["anchor"]
                f.write(json.dumps(dict(id=row["id"],repo=row["repo"],predictions=preds,copied=bool(row["copy"]),anchor_found=row["anchor_found"]))+"\n")
        tmp.replace(dest);print("official local 1.5B",idx,len(rows),len(jobs),round(time.monotonic()-started,1),flush=True)
if __name__=="__main__":main()

