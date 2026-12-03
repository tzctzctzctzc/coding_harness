"""Run predeclared arms on the same vLLM engine; the optional grammar only constrains the first member."""
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import time
import os
import argparse
from air_chunks import ROOT,CACHE,dataset
from air_routes import choices,dependencies
from transformers import AutoTokenizer
from vllm import LLM,SamplingParams
from vllm.sampling_params import StructuredOutputsParams

def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()

def same_length_cursor(tok,text,file,num_tokens):
    marker="\n'''\n# "+file+"\n"
    retrieved,local=text.rsplit(marker,1)
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    head=enc(retrieved+marker)
    end=[tok.convert_tokens_to_ids("<|fim_prefix|>")]+enc(local)+[tok.convert_tokens_to_ids("<|fim_suffix|>"),tok.convert_tokens_to_ids("<|fim_middle|>")]
    excess=len(head)+len(end)-num_tokens
    if excess<0 or not len(head)>excess:raise ValueError(("unexpected tokenizer boundary",excess))
    # Make room for cursor markers by dropping a few tokens of the most distant
    # retrieved excerpt. Every pair has exactly the original number of input IDs.
    cut=min(len(head)-excess,max(0,len(enc(retrieved.split("\n",2)[0]+"\n"+retrieved.split("\n",2)[1]+"\n"))))
    seq=head[:cut]+head[cut+excess:]+end
    assert len(seq)==num_tokens
    return {"prompt_token_ids":seq}

def insert_witness(tok,text,file,hint,title="Receiver members and calls"):
    if not hint:return text
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    ids=enc(text);sep=tok.convert_tokens_to_ids("<|file_sep|>")
    target=ids.index(tok.convert_tokens_to_ids("<|fim_prefix|>"))
    bounds=[i for i,t in enumerate(ids[:target]) if t==sep]
    if len(bounds)<2:return text
    first,last=bounds[0],bounds[-1]
    size=min(350,max(0,(last-first)//2))
    extra=enc("<|file_sep|>"+title+"\n"+hint+"\n")[:size]
    if len(extra)<12:return text
    return {"prompt_token_ids":ids[:first]+ids[first+len(extra):last]+extra+ids[last:]}

def plain_witness(tok,text,file,hint,n):
    if not hint:return text
    marker="\n'''\n# "+file+"\n"
    external,visible=text.rsplit(marker,1)
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    left=enc(external);evidence=enc("\n"+hint+"\n")[:300];tail=enc(marker+visible)
    omit=len(left)+len(evidence)+len(tail)-n
    if not 0<=omit<len(left)-8:return text
    ids=left[:8]+left[8+omit:]+evidence+tail
    assert len(ids)==n
    return {"prompt_token_ids":ids}

def copy_constraint(proposal):
    if not proposal:return ""
    line=proposal.splitlines()[0].strip()
    if not line or line.startswith("#"):return ""
    call=line.find("(")
    prefix=line[:call+1] if 3<=call<=85 else line[:85]
    if not re.search(r"[A-Za-z_]\w{2,}",prefix):return ""
    escaped="".join("\\"+x if x in r"\.^$|?*+()[]{}" else x for x in prefix)
    return r"[ \t\n]{0,12}"+escaped+r"[\s\S]*"

def next_line_prompt(tok,mode,base,filename,n,visible,hint=""):
    marker="\n'''\n# "+filename+"\n"
    external,local=base.rsplit(marker,1)
    indent=""
    if "indent" in mode:
        recent=[s for s in visible.splitlines() if s.strip() and not s.lstrip().startswith("#")]
        if recent:
            last=recent[-1].expandtabs(4)
            spaces=len(last)-len(last.lstrip())
            if last.rstrip().endswith((":","(","[","{")):spaces+=4
            indent=" "*min(80,spaces)
    encode=lambda s:tok.encode(s,add_special_tokens=False)
    if mode.startswith("long_"):
        cursor=encode(visible+"\n"+indent)[-max(1,min(6144,n-1000)):]
        if "suffix" in mode:
            start=tok.convert_tokens_to_ids("<|fim_prefix|>");end=tok.convert_tokens_to_ids("<|fim_suffix|>");middle=tok.convert_tokens_to_ids("<|fim_middle|>")
            local=[start]+cursor+[end]
            room=n-len(local)-1
            # Use only retrieved repository code after this FIM delimiter. The original file's right side is never read.
            code=external.removeprefix("'''").strip("\n")
            relevant=encode("\n\n# Repository API uses\n"+hint+"\n")[:300] if hint else []
            external_ids=encode("\n\n"+code)
            keep=max(0,room-len(relevant));context=(external_ids[-keep:] if keep else [])+relevant[:room]
            ids=local+context+[middle]
            assert len(ids)<=n<=8000
            return {"prompt_token_ids":ids},len(ids)
        localhead=encode(marker)
        if "native" in mode:
            cursor=[tok.convert_tokens_to_ids("<|fim_prefix|>")]+cursor+[tok.convert_tokens_to_ids("<|fim_suffix|>"),tok.convert_tokens_to_ids("<|fim_middle|>")]
        extra=encode("\n"+hint+"\n")[:400] if hint else []
        room=max(0,n-len(cursor)-len(localhead))
        extra=extra[:room];keep=room-len(extra)
        distant=encode(external)
        kept=distant[-keep:] if keep else []
        ids=kept+extra+localhead+cursor
        assert len(ids)<=n<=8000
        return {"prompt_token_ids":ids},len(ids)
    left=encode(external+marker)
    right=encode(local+"\n"+indent)
    if "native" in mode:
        right=[tok.convert_tokens_to_ids("<|fim_prefix|>")]+right+[tok.convert_tokens_to_ids("<|fim_suffix|>"),tok.convert_tokens_to_ids("<|fim_middle|>")]
    excess=max(0,len(left)+len(right)-n)
    if excess>len(left)-4:raise ValueError("insufficient external context to fit the cursor")
    ids=left[:4]+left[4+excess:]+right
    return {"prompt_token_ids":ids},len(ids)

def callsite_hint(mode,examples,adapted):
    lines=[]
    if "reachable" in mode or "hybrid" in mode:
        for row in examples[:3]:
            lines.extend(("# "+row["path"],row["signature"],row["previous"],row["statement"]))
    if "transfer" in mode or "hybrid" in mode:
        for row in adapted[:2]:
            if row["run"]>=2 or row["literal"]>=2:
                lines.extend(("# Similar continuation from "+row["file"],"\n".join(row["text"].splitlines()[:3])))
    return "\n".join(s for s in lines if s)

def member_context(tok,seq,mode,info,path,visible):
    if not info["known"] and not info["choices"] and "suffix" not in mode:return {"prompt_token_ids":seq}
    encode=lambda s:tok.encode(s,add_special_tokens=False)
    mark=lambda s:tok.convert_tokens_to_ids("<|"+s+"|>")
    header=[mark("file_sep")]+encode(path+"\n")
    pos=next(i-len(header) for i in range(len(seq)-1,len(header)-1,-1) if seq[i]==mark("fim_prefix") and seq[i-len(header):i]==header)
    recent=seq[pos:]
    if "suffix" in mode:
        target=seq[pos+len(header)+1:-2]
        assert seq[-2:]==[mark("fim_suffix"),mark("fim_middle")]
        exterior=seq[:pos]
        budget=len(seq)-len(target)-3
        if mode=="member_suffix_long":
            target=encode(visible)[-max(1,min(5300,len(seq)-600)):]
            budget=len(seq)-len(target)-3
        context=exterior[-budget:] if budget>0 else []
        ids=[mark("fim_prefix")]+target+[mark("fim_suffix")]+context+[mark("fim_middle")]
        assert len(ids)<=len(seq)<=8000
        return {"prompt_token_ids":ids}
    if mode=="member_long_calls":
        local=encode(visible)[-max(1,min(4096,len(seq)-len(header)-700)):]
        recent=header+[mark("fim_prefix")]+local+[mark("fim_suffix"),mark("fim_middle")]
    slots=max(0,len(seq)-len(recent))
    lines=[]
    if mode!="member_names":
        for row in info["choices"][:7]:
            lines.append("# "+row["file"]+" | "+row["tail"])
    for z in info["known"][:24]:
        lines.append(z["decl"] if z["kind"] in ("function","class") else z["name"])
    if len(info["known"])>24:lines.append("# Other members: "+", ".join(z["name"] for z in info["known"][24:]))
    extra=([mark("file_sep")]+encode("Repository API declarations and uses\n"+"\n".join(lines)+"\n"))[:min(680,slots//2)]
    keep=slots-len(extra)
    if keep==0:base=[]
    elif keep<pos:
        prefix=min(16,keep)
        base=seq[:prefix]+(seq[pos-(keep-prefix):pos] if keep>prefix else [])
    else:base=seq[:pos]
    ids=base+extra+recent
    assert len(ids)<=len(seq)<=8000
    return {"prompt_token_ids":ids}

def run(split,selection,first=None,output_dir=None,export_prompts=None,shared=None,queue=None,primary=None,between_batches=None):
    execution=os.environ.get("AIR_EXECUTION","eager")
    if execution not in ("eager","upstream"):raise ValueError(execution)
    rank=ROOT/"results/air_rank_official";compact=ROOT/"results/air_compact"
    out=Path(output_dir) if output_dir else ROOT/"results/air_predictions"
    if shared is None:shared={"engine":None,"texts":{},"lengths":{}}
    out.mkdir(parents=True,exist_ok=True);cached=shared["texts"];done=set();observed_lengths=shared["lengths"]
    previous=list(out.glob("*.jsonl"))
    if output_dir is None:
        selected=ROOT/"results/air_method_trials/full_upstream"
        previous=list(compact.glob("*_predictions.jsonl"))+list(selected.glob("*.jsonl"))+previous
    for p in ([] if export_prompts else previous):
        for z in map(json.loads,p.read_text().splitlines()):
            if z.get("execution","eager")!=execution:continue
            cached[z["sha256"]]=z["text"]
            if z.get("generated_tokens") is not None:
                observed_lengths[z["sha256"]]=(z["engine_input_tokens"],z["generated_tokens"])
            if p.parent==out and p.name.endswith("_"+split+".jsonl"):done.add((z["id"],z["arm"]))
    staticfile=ROOT/f"results/air_static_{split}.jsonl"
    static={r["id"]:{m["name"] for m in r["members"] if m["name"].isascii() and m["name"].isidentifier()} for r in map(json.loads,staticfile.read_text().splitlines())} if staticfile.exists() else {}
    panels=json.loads((ROOT/"results/larger_panel_ids.json").read_text())
    witpath=ROOT/f"results/air_witness_{split}.jsonl"
    witnesses={r["id"]:r for r in map(json.loads,witpath.read_text().splitlines())} if witpath.exists() else {}
    analog_path=ROOT/f"results/air_analogy_{split}.jsonl"
    analog={r["id"]:r["hints"] for r in map(json.loads,analog_path.read_text().splitlines())} if analog_path.exists() else {}
    active={};paths={};prefixes={}
    for tag in selection:
        ds=dataset(tag);paths.update({r["metadata"]["task_id"]:r["metadata"]["file"] for r in ds})
        prefixes.update({r["metadata"]["task_id"]:r["prompt"] for r in ds})
        eligible={r["metadata"]["task_id"] for r in ds if (CACHE/(r["metadata"]["repository"]+".pkl.gz")).exists()}
        if split!="full":eligible&=set(panels[tag][split])
        if first:eligible&=set(panels[tag][split][:first])
        active[tag]=eligible
    tasks={};group=defaultdict(list);tok=None
    for tag,requested in selection.items():
        route=choices(tag,split,requested)
        arms=dependencies(tag,requested)
        hints={}
        if any(a.startswith("long_") and any(w in a for w in ("reachable","hybrid","transfer")) for a in arms):
            for kind,prefix in (("reachable","air_reachable"),("adapted","air_adapt_calls")):
                if (kind=="reachable" and not any("reachable" in a or "hybrid" in a for a in arms)) or (kind=="adapted" and not any("transfer" in a or "hybrid" in a for a in arms)):continue
                with (ROOT/f"results/{prefix}_full.jsonl").open() as stream:
                    hints[kind]={r["id"]:r["choices"] for r in map(json.loads,stream)}
        special={"typed_air","cursor_air","cursor_joint","typed_cursor_joint","copy_air","copy_boundary","analogy_boundary"}
        member_modes={"member_calls","member_names","member_long_calls","member_suffix","member_suffix_long"}
        members={}
        if member_modes.intersection(arms):
            with (ROOT/"results/air_member_calls_full.jsonl").open() as f:
                members={r["id"]:r for r in map(json.loads,f)}
        native=[a for a in arms if a in {"native_air","native_joint","source_native"}|member_modes]
        equal="matched_compact_air"
        ordinary=[a for a in arms if a!=equal and a not in native and (a in special or not a.startswith(("compact_","typed_","witness_","analogy_")))]
        def constraint(tid):
            names=static.get(tid,set())
            if not 1<=len(names)<=128:return ""
            return " ?("+"|".join(map(re.escape,sorted(names)))+r")([^a-zA-Z0-9_][\s\S]*)?"
        def add(row,k,text,n,regex=""):
            tid=row["id"]
            if tid not in active[tag]:return
            aliases=[a for a in requested if route.get(tid,{}).get(a,a)==k and (tid,a) not in done]
            if not aliases:return
            packed=text if isinstance(text,str) else json.dumps(text,separators=(",",":"))
            plain=digest(packed);h=digest(regex+"\0"+packed) if regex else plain
            tasks[h]=(text,regex,n,plain)
            group[h].extend((tag,tid,a,row["repo"],k) for a in aliases)
        if ordinary:
            for p in sorted(rank.glob(f"{tag}_{split}_*.jsonl.gz")):
                with gzip.open(p,"rt") as f:
                    for row in map(json.loads,f):
                        if row["id"] not in active[tag]:continue
                        for k in ordinary:
                            base=k.removeprefix("typed_").removeprefix("cursor_").removeprefix("copy_").removeprefix("analogy_")
                            if k=="air_newline":base="air"
                            nextline=k.startswith("long_") or k in ("air_native_newline","boundary_native","boundary_indent","boundary_indent_native")
                            if nextline:base="air" if k=="air_native_newline" or k.startswith("long_") else "joint"
                            text=row["arms"][base];n=row["meta"]["tokens"][base]
                            if nextline:
                                if tok is None:tok=AutoTokenizer.from_pretrained(ROOT/"assets/Qwen2.5-Coder-7B")
                                tid=row["id"]
                                hint=callsite_hint(k,hints.get("reachable",{}).get(tid,[]),hints.get("adapted",{}).get(tid,[]))
                                text,n=next_line_prompt(tok,k,text,paths[tid],n,prefixes[tid],hint)
                            if k=="air_newline":
                                if tok is None:tok=AutoTokenizer.from_pretrained(ROOT/"assets/Qwen2.5-Coder-7B")
                                count=len(tok.encode(text+"\n",add_special_tokens=False))
                                if count<=8000:text,n=text+"\n",count
                            if "cursor_" in k:
                                if tok is None:tok=AutoTokenizer.from_pretrained(ROOT/"assets/Qwen2.5-Coder-7B")
                                text=same_length_cursor(tok,text,paths[row["id"]],n)
                            regex=constraint(row["id"]) if k.startswith("typed_") else ""
                            if k.startswith("copy_"):regex=copy_constraint(witnesses[row["id"]]["copy"])
                            if k.startswith("analogy_"):
                                if tok is None:tok=AutoTokenizer.from_pretrained(ROOT/"assets/Qwen2.5-Coder-7B")
                                text=plain_witness(tok,text,paths[row["id"]],analog[row["id"]],n)
                            add(row,k,text,n,regex)
        if native:
            with gzip.open(ROOT/f"results/air_native_{tag}_{split}.jsonl.gz","rt") as f:
                for row in map(json.loads,f):
                    if row["id"] not in active[tag]:continue
                    for k in native:
                        if k in member_modes:
                            if tok is None:tok=AutoTokenizer.from_pretrained(ROOT/"assets/Qwen2.5-Coder-7B")
                            tid=row["id"];prompt=member_context(tok,row["arms"]["source_native"],k,members[tid],paths[tid],prefixes[tid])
                            add(row,k,prompt,len(prompt["prompt_token_ids"]))
                        else:add(row,k,{"prompt_token_ids":row["arms"][k]},row["n"])
        if equal in arms:
            with gzip.open(ROOT/f"results/air_equal_compact_{tag}_{split}.jsonl.gz","rt") as f:
                for row in map(json.loads,f):
                    if row["id"] in active[tag]:add(row,equal,{"prompt_token_ids":row["ids"]},row["n"])
        variants=[a for a in arms if a!=equal and a not in ordinary and a not in native]
        if variants:
            with gzip.open(compact/f"{tag}_{split}_inputs.jsonl.gz","rt") as f:
                for row in map(json.loads,f):
                    if row["id"] not in active[tag]:continue
                    for k in variants:
                        src="compact_fim_joint" if "witness_" in k or k.startswith("analogy_") else (k.replace("typed_","compact_",1) if k.startswith("typed_") else k)
                        x=row["arms"][src];regex=constraint(row["id"]) if k.startswith("typed_") else ""
                        text=x["text"]
                        if "witness_" in k:
                            if tok is None:tok=AutoTokenizer.from_pretrained(ROOT/"assets/Qwen2.5-Coder-7B")
                            text=insert_witness(tok,text,paths[row["id"]],witnesses[row["id"]]["hints"])
                        if k.startswith("analogy_"):
                            if tok is None:tok=AutoTokenizer.from_pretrained(ROOT/"assets/Qwen2.5-Coder-7B")
                            text=insert_witness(tok,text,paths[row["id"]],analog[row["id"]],"Earlier continuation examples")
                        add(row,k,text,x["n"],regex)
    expected={(tid,k) for tag,ids in active.items() for tid in ids for k in selection[tag]}
    prepared=done|{(tid,k) for details in group.values() for _,tid,k,_,_ in details}
    if expected-prepared:raise ValueError(("incomplete retrieval",len(expected-prepared),sorted(expected-prepared)[:4]))
    if export_prompts:
        target=Path(export_prompts);temp=target.with_suffix(".tmp")
        with gzip.open(temp,"wt",compresslevel=4,encoding="utf8") as f:
            for h,(prompt,expression,n,plain) in tasks.items():
                row=dict(sha256=h,prompt_sha256=plain,prompt=prompt,regex=expression,input_tokens=n,assignments=group[h])
                f.write(json.dumps(row,separators=(",",":"))+"\n")
        temp.replace(target)
        print("exported frozen prompts",len(tasks),"assignments",len(expected))
        return
    def priority(h):
        return 0 if not primary or any(a in primary.get(tag,()) for tag,_,a,_,_ in group[h]) else 1
    hashes=sorted(tasks,key=lambda h:(h not in cached,priority(h),group[h][0][3],group[h][0][1],tasks[h][2]))
    clock=time.monotonic();engine=shared["engine"]
    streams={tag:(out/f"{tag}_{split}.jsonl").open("a") for tag in selection}
    generic=SamplingParams(temperature=0,max_tokens=48)
    for i in range(0,len(hashes),128):
        if queue and engine is not None:
            pending=sorted(Path(queue).glob("*.json"))
            if pending:
                path=pending[0]
                try:
                    job=json.loads(path.read_text())
                    print("start queued comparison",path.stem,flush=True)
                    run(job["split"],job["selection"],job.get("first"),ROOT/job["output_dir"],shared=shared)
                except (ValueError, OSError, KeyError, AssertionError) as err:
                    path.rename(path.with_suffix(".failed"))
                    print("comparison failed",path.stem,repr(err),flush=True)
                else:
                    path.rename(path.with_suffix(".done"))
                    print("finished queued comparison",path.stem,flush=True)
        if between_batches and between_batches(shared["engine"]):between_batches=None
        batch=hashes[i:i+128];new=[h for h in batch if h not in cached]
        if new:
            if engine is None:
                model_path=str(ROOT/"assets/Qwen2.5-Coder-7B")
                if execution=="upstream":
                    from generator import Generator
                    original=Generator(model_path)
                    if original.backend!="vllm":raise RuntimeError("upstream vLLM initialization failed")
                    engine=original.llm
                else:
                    engine=LLM(model=model_path,dtype="bfloat16",max_model_len=10000,
                               gpu_memory_utilization=float(os.environ.get("AIR_GPU_FRACTION",".78")),
                               max_num_seqs=int(os.environ.get("AIR_MAX_SEQS","64")),enforce_eager=True)
                shared["engine"]=engine
            params=[SamplingParams(temperature=0,max_tokens=48,structured_outputs=StructuredOutputsParams(regex=tasks[h][1])) if tasks[h][1] else generic for h in new]
            res=engine.generate([tasks[h][0] for h in new],params,use_tqdm=False)
            for h,r in zip(new,res):
                cached[h]=r.outputs[0].text
                actual=(len(r.prompt_token_ids),len(r.outputs[0].token_ids))
                if actual[0]>8000 or actual[1]>48:raise ValueError(("engine token budget exceeded",h,actual))
                observed_lengths[h]=actual
        for h in batch:
            text,regex,n,plain=tasks[h]
            for tag,tid,k,repo,chosen in group[h]:
                z=dict(id=tid,repo=repo,arm=k,selected_arm=chosen,execution=execution,sha256=h,prompt_sha256=plain,input_tokens=n,text=cached[h],grammar=bool(regex))
                if h in observed_lengths:z["engine_input_tokens"],z["generated_tokens"]=observed_lengths[h]
                streams[tag].write(json.dumps(z)+"\n");done.add((tid,k))
        for f in streams.values():f.flush()
        print("paired study predictions",len(done&expected),"/",len(expected),"seconds",round(time.monotonic()-clock),flush=True)
    for f in streams.values():f.close()
    assert expected<=done

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("split");parser.add_argument("selection");parser.add_argument("--first",type=int)
    parser.add_argument("--output-dir",help="Use only predictions from this separate directory when reproducing the run.")
    parser.add_argument("--export-prompts",help="Write assigned prompts and hashes to a gzip file without running inference.")
    args=parser.parse_args()
    main_full=args.split=="full" and not args.output_dir and not args.export_prompts
    primary=None;queue=None
    if main_full and os.environ.get("AIR_JOB_QUEUE"):
        queue=os.environ["AIR_JOB_QUEUE"]
        frozen=json.loads((ROOT/"results/air_frozen_methods.json").read_text())
        primary={tag:("air",m["primary"]) for tag,m in frozen.items()}
    run(args.split,json.loads(Path(args.selection).read_text()),args.first,args.output_dir,args.export_prompts,queue=queue,primary=primary)
