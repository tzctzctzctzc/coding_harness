"""Check proposed completions against known code on the left of the cursor."""
import argparse
from collections import Counter
import gzip
import json
import re
from zipfile import ZipFile

from air_multimodel_table1 import FIM, references, rows, write_json
from air_output_policy import clean, variants
from air_repo_open_call_budget import complete_call
from air_repo_layout_iteration import QWEN_7B, weights
from air_table1 import RESULTS, read

RUN = RESULTS/"air_prefix_recovery"


def model_drafts(model, tag):
    if model == QWEN_7B:
        name = "air_dual_evidence.zip"
        entry = f"air_method_trials/full_upstream/{tag}_full.jsonl"
        primary = "source_native" if tag=="cceval" else "long_local_native"
        secondary = "air"
    else:
        name = "air_table1_v1_evidence.zip"
        entry = f"results/air_multimodel_table1/{model}/predictions.jsonl"
        primary, secondary = ("air","harness") if tag=="repoapi" and model!="Qwen2.5-Coder-3B" else ("harness","air")
    out = {}
    with ZipFile(RESULTS/name) as z, z.open(entry) as stream:
        for r in map(json.loads,stream):
            if r.get("tag",tag) != tag or r["arm"] not in (primary,secondary):
                continue
            slot = 0 if r["arm"]==primary else 1
            out.setdefault(r["id"],{})[slot]=r["text"]
    if model==QWEN_7B and tag=="cceval":
        for r in rows(RESULTS/"air_missing_fallback_predictions.jsonl"):
            out[r["id"]]=dict(enumerate([r["text"]]*2))
    return out


def surface(text,cross):
    initial=clean(text).strip()
    if not initial:
        return ""
    if not cross:
        stmt=complete_call(initial)
        if stmt:
            return stmt.strip()
    first=initial.splitlines()[0]
    return re.split(r"<\|(?:fim_|file_|endof)|<fim_|<｜fim",first,1)[0].strip()


def prepare(model,phase):
    from air_early_source import model_tokenizer
    from air_verify_multimodel_table1 import load_definitions
    tok=model_tokenizer(model)
    enc=lambda s:tok.encode(s,add_special_tokens=False).ids
    directory=RUN/model
    directory.mkdir(exist_ok=True,parents=True)
    defs=load_definitions()
    for tag,source in [("cceval","air_member_calls_full.jsonl"),("repoapi","air_adapt_calls_full.jsonl")]:
        cross=tag=="cceval"
        refs=references(tag)
        ids=read("larger_panel_ids.json")[tag].get(phase,list(refs))
        choices={r["id"]:r["choices"] for r in rows(RESULTS/source)}
        old=model_drafts(model,tag)
        assert set(old)==set(refs)
        with gzip.open(directory/f"{phase}_{tag}.jsonl.gz","wt",encoding="utf8") as f:
            for i in ids:
                ref=refs[i]
                m=ref["metadata"]
                left=ref["prompt"] + ("" if cross else "\n")
                options=[]
                def add(text,origin):
                    rep=surface(text,cross)
                    if origin=="source" and (not rep or len(enc(rep))>48):
                        return
                    if not any(x["surface"]==rep for x in options):
                        options.append(dict(text=rep if origin=="source" else text,surface=rep,origin=origin))
                for idx in (0,1):
                    raw=old[i][idx]
                    if not cross:
                        raw=variants(raw,ref["prompt"],m["file"],defs[m["repository"]],"",None)["repo_call"]
                    add(raw,"primary" if idx==0 else "other_model_prompt")
                for x in choices.get(i,[])[:3]:
                    if x["file"]==m["file"]:
                        assert x["line"] < len(ref["prompt"].splitlines())
                    add(x["tail"] if cross else x["text"],"source")
                # No answer labels, hidden suffix, or other questions' predictions are sent for scoring.
                f.write(json.dumps(dict(id=i,left=left[-6000:],options=options))+"\n")
        print(model,tag,phase,len(ids),flush=True)


def forward_score(model,phase,limit):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(weights(model)),local_files_only=True)
    net=AutoModelForCausalLM.from_pretrained(str(weights(model)),torch_dtype=torch.bfloat16,
                                              local_files_only=True).to("cuda").eval()
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    pre,suf,mid=[tok.convert_tokens_to_ids(t) for t in FIM.get(model,FIM["Qwen2.5-Coder-3B"])]
    assert all(x is not None and x!=tok.unk_token_id for x in (pre,suf,mid))
    directory=RUN/model
    @torch.inference_mode()
    def batch_score(examples):
        # Only project supervised positions onto the vocabulary.
        lengths=[len(s) for _,s in examples]
        mx=max(lengths)
        x=torch.zeros((len(examples),mx),device="cuda",dtype=torch.long)
        for b,(_,s) in enumerate(examples):
            x[b,:len(s)]=torch.tensor(s,device="cuda")
        hidden=net.model(input_ids=x,use_cache=False).last_hidden_state
        indices=[(b,j) for b,(n,s) in enumerate(examples) for j in range(len(s)-n-1,len(s)-1)]
        bs,js=zip(*indices)
        logits=net.lm_head(hidden[bs,js]).float()
        targets=x[list(bs),[j+1 for j in js]]
        values=-torch.nn.functional.cross_entropy(logits,targets,reduction="none").cpu()
        return [float(g.mean()) for g in values.split([n for n,_ in examples])]

    for tag in ("cceval","repoapi"):
        items=list(rows(directory/f"{phase}_{tag}.jsonl.gz"))[:limit]
        dest=directory/f"{phase}_{tag}_{limit or 'all'}_scores.jsonl"
        if dest.is_file():
            existing={r["id"] for r in rows(dest)}
        else:
            existing=set()
        assert existing <= {r["id"] for r in items}
        with dest.open("a",encoding="utf8") as f:
            for start in range(0,len(items),32):
                part=[r for r in items[start:start+32] if r["id"] not in existing]
                jobs=[]
                out={r["id"]:[{} for _ in r["options"]] for r in part}
                for r in part:
                    left=r["left"]
                    line=left.rstrip().split("\n")[-1]
                    # A reverse FIM query hides the receiver or previous source line.
                    if tag=="cceval":
                        anchor=re.search(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*\.\s*$",left)
                        n=len(enc(anchor[0])) if anchor else 6
                    else:
                        n=len(enc(line.lstrip()+"\n"))
                    pref=enc(left)[-320:]
                    if len(pref)<2:
                        continue
                    n=max(1,min(24,n,len(pref)-1))
                    for j,option in enumerate(r["options"]):
                        answer=enc(option["surface"])[:48]
                        if not answer:
                            continue
                        for arm,cond,target in (("forward",[pre]+pref+[suf,mid],answer),
                                                ("recover",[pre]+pref[:-n]+[suf]+answer+[mid],pref[-n:])):
                            jobs.append((r["id"],j,arm,len(target),cond+target))
                for pos in range(0,len(jobs),8):
                    pack=jobs[pos:pos+8]
                    values=batch_score([(n,s) for _,_,_,n,s in pack])
                    for (i,j,arm,_,_),v in zip(pack,values):
                        out[i][j][arm]=v
                for r in part:
                    f.write(json.dumps(dict(id=r["id"],scores=out[r["id"]]))+"\n")
                f.flush()
                if part:
                    print(model,tag,start+len(part),len(items),flush=True)


def evaluate(model,phase,limit):
    from air_score import score
    directory=RUN/model
    for tag in ("cceval","repoapi"):
        data=references(tag)
        packed={r["id"]:r["options"] for r in rows(directory/f"{phase}_{tag}.jsonl.gz")}
        evaluated=list(rows(directory/f"{phase}_{tag}_{limit or 'all'}_scores.jsonl"))
        assert len({r["id"] for r in evaluated})==len(evaluated)
        stats={}
        for mode in ("all","source_only","two_prompts"):
            for margin in (0,.25,.75):
                for weight in (0,1,3):
                    result=Counter()
                    for r in evaluated:
                        opts=packed[r["id"]]
                        gold=data[r["id"]]["groundtruth"]
                        ok=[score(gold,x["text"]) for x in opts]
                        result["n"]+=1
                        result["baseline"]+=ok[0]
                        allowed=[j for j,o in enumerate(opts) if j==0 or mode=="all" or
                                 (mode=="source_only" and o["origin"]=="source") or
                                 (mode=="two_prompts" and o["origin"]=="other_model_prompt")]
                        result["oracle"]+=max(ok[j] for j in allowed)
                        ranks=[s["forward"]+weight*s["recover"] if s else -1e8 for s in r["scores"]]
                        best=max(allowed,key=ranks.__getitem__)
                        select=best if ranks[best]>ranks[0]+margin else 0
                        result.update(changed=int(select!=0),wins=int(ok[select]>ok[0]),losses=int(ok[select]<ok[0]))
                    result["correct"]=result["baseline"]+result["wins"]-result["losses"]
                    stats[f"{mode}_w{weight}_m{margin}"]=result
        write_json(directory/f"{phase}_{tag}_{limit or 'all'}_metrics.json",stats)
        print(tag,[(k,v["baseline"],v["correct"],v["oracle"]) for k,v in stats.items() if k.endswith("m0.25")],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("prepare","score","evaluate"))
    p.add_argument("model")
    p.add_argument("phase",choices=("dev","confirm","full"))
    p.add_argument("--limit",type=int)
    args=p.parse_args()
    if args.action=="prepare":
        prepare(args.model,args.phase)
    elif args.action=="score":
        forward_score(args.model,args.phase,args.limit)
    else:
        evaluate(args.model,args.phase,args.limit)
