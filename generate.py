"""Generate model predictions. This entry point never opens reference answers."""
import argparse
import json
import time
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from prepare import ASSETS, RESULTS, load_jsonl, write_line

def prefix_ids(tok, entry, budget):
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    cross=enc(entry["context"][:15360])[:1536]
    path=enc("\n\n# file path: "+entry["path"]+"\n\n")
    space=max(1,budget-len(cross)-len(path)-10)
    return cross+path+enc(entry["left"])[-space:]

def encode_prompt(tok, entry, mode):
    if mode=="left":
        return prefix_ids(tok,entry,2048)
    suffix=tok.encode(entry["right"][:4000],add_special_tokens=False)[:256]
    pre=prefix_ids(tok,entry,2048-len(suffix)-3)
    return ([tok.convert_tokens_to_ids("<|fim_prefix|>")]+pre+
            [tok.convert_tokens_to_ids("<|fim_suffix|>")]+suffix+
            [tok.convert_tokens_to_ids("<|fim_middle|>")])

def main():
    p=argparse.ArgumentParser()
    p.add_argument("tag");p.add_argument("model");p.add_argument("mode",choices=["left","fim","left_api","fim_api"])
    p.add_argument("samples",type=int);p.add_argument("--limit",type=int,default=99999)
    p.add_argument("--batch",type=int,default=14);p.add_argument("--tokens",type=int,default=64)
    args=p.parse_args()
    torch.set_num_threads(3);torch.manual_seed(11627)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(11627)
    tag=f"{args.tag}_{args.model}_{args.mode}_n{args.samples}"
    inputs=load_jsonl(RESULTS/(args.tag+"_inputs.jsonl"))[:args.limit]
    dest=RESULTS/(tag+".jsonl")
    already={x["id"] for x in load_jsonl(dest)} if dest.exists() else set()
    inputs=[x for x in inputs if x["id"] not in already]
    if not inputs:return
    path=ASSETS/("Qwen2.5-Coder-"+args.model)
    tok=AutoTokenizer.from_pretrained(path,padding_side="left")
    model=AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.float16).eval().cuda()
    mode=args.mode.split("_")[0]
    if args.mode.endswith("_api"):
        catalogs={r["id"]:r[mode] for r in load_jsonl(RESULTS/(args.tag+"_api.jsonl"))}
        for entry in inputs:
            cat=catalogs[entry["id"]]
            if cat:entry["context"]=cat+"\n\n"+entry["context"]
    prompts=[encode_prompt(tok,r,mode) for r in inputs]
    batch=max(1,args.batch//args.samples)
    print(tag,"tasks",len(inputs),"batch",batch,"GPU",torch.cuda.get_device_name(),"torch",torch.__version__,flush=True)
    t0=time.monotonic()
    with torch.inference_mode(),dest.open("a") as f:
        for idx in range(0,len(inputs),batch):
            items=prompts[idx:idx+batch]; width=max(map(len,items))
            ids=torch.tensor([[tok.pad_token_id]*(width-len(item))+item for item in items],device="cuda")
            mask=torch.tensor([[0]*(width-len(item))+[1]*len(item) for item in items],device="cuda")
            config=dict(max_new_tokens=args.tokens,pad_token_id=tok.pad_token_id,do_sample=args.samples>1,
                num_return_sequences=args.samples,use_cache=True)
            if args.samples>1:config.update(temperature=.8,top_p=.95,top_k=0)
            seq=model.generate(ids,attention_mask=mask,**config)[:,width:]
            decoded=tok.batch_decode(seq,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            for j,item in enumerate(items):
                write_line(f,dict(id=inputs[idx+j]["id"],predictions=decoded[j*args.samples:(j+1)*args.samples]))
            f.flush()
            if idx%max(batch,20//batch*batch)==0 or idx+batch>=len(inputs):
                print(tag,idx+len(items),"/",len(inputs),"elapsed",round(time.monotonic()-t0,1),
                      "max_GiB",round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
if __name__=="__main__":main()

