"""Check a fixed development prefix against Hugging Face using the exact same prompt IDs."""
import gzip
import json
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, StoppingCriteria, StoppingCriteriaList
from prepare import ASSETS,RESULTS,write_line

def main(limit,scope):
    model_dir=ASSETS/"Qwen2.5-Coder-1.5B"
    tok=AutoTokenizer.from_pretrained(model_dir,padding_side="left")
    model=AutoModelForCausalLM.from_pretrained(model_dir,torch_dtype=torch.float16).cuda().eval()
    pack="scope" if scope else "prompts"
    with gzip.open(RESULTS/f"dev_{pack}.jsonl.gz","rt") as f:rows=[json.loads(line) for line in f][:limit]
    if scope:
        modes=["left_newline_uses","left_newline_scope"]
        rows=[r for r in rows if r["prompts"][modes[0]]!=r["prompts"][modes[1]]]
    else:modes=["left_newline","left_newline_uses","fim"]
    work=[(r["id"],m,r["prompts"][m]) for r in rows for m in modes]
    print("decoding",len(rows),"tasks",len(work),"prompts",flush=True)
    class LineStop(StoppingCriteria):
        def __init__(self,width):self.width=width
        def __call__(self,input_ids,scores,**kw):
            decoded=tok.batch_decode(input_ids[:,self.width:],skip_special_tokens=True,clean_up_tokenization_spaces=False)
            return torch.tensor(["\n" in text for text in decoded],device=input_ids.device)
    dst="dev_scope_transformers.jsonl" if scope else "dev_transformers_check.jsonl"
    with torch.inference_mode(),(RESULTS/dst).open("w") as f:
        for i in range(0,len(work),3):
            chunk=work[i:i+3];width=max(len(w[2]) for w in chunk)
            ids=torch.tensor([[tok.pad_token_id]*(width-len(seq))+seq for _,_,seq in chunk],device="cuda")
            mask=torch.tensor([[0]*(width-len(seq))+[1]*len(seq) for _,_,seq in chunk],device="cuda")
            gen=model.generate(ids,attention_mask=mask,max_new_tokens=64,pad_token_id=tok.pad_token_id,do_sample=False,stopping_criteria=StoppingCriteriaList([LineStop(width)]))
            values=tok.batch_decode(gen[:,width:],skip_special_tokens=True,clean_up_tokenization_spaces=False)
            for (tid,m,_),v in zip(chunk,values):
                write_line(f,dict(id=tid,mode=m,prediction=v.split("\n",1)[0]))
            f.flush()
    print("checked",len(work),"peak_gpu_GiB",round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--limit",default=12,type=int);p.add_argument("--scope",action="store_true");a=p.parse_args();main(a.limit,a.scope)

