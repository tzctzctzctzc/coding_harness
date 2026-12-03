"""Retain the exact local cursor and translate ranked source file headers into Qwen's repository format."""
import gzip
import hashlib
import json
import re
from air_chunks import ROOT, dataset
from air_cursor_heal import records

R=ROOT/"results"
T=R/"air_method_trials"
D=R/"air_cursor_heal"
ARM="native_long_files"


def prepare():
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(ROOT/"assets/Qwen2.5-Coder-7B/tokenizer.json"))
    encode=lambda s:tok.encode(s,add_special_tokens=False).ids
    repo_marker,file_marker,prefix=(tok.token_to_id(s) for s in ("<|repo_name|>","<|file_sep|>","<|fim_prefix|>"))
    local={}
    for r in records(T/"full_replay.jsonl.gz"):
        for tag,i,arm,repo,_ in r["assignments"]:
            if tag=="repoapi" and arm=="long_local_native":
                ids=r["prompt"]["prompt_token_ids"]
                loc=len(ids)-1-ids[::-1].index(prefix)
                local[i]=(ids[loc:],len(ids),r["sha256"])
    paths={r["metadata"]["task_id"]:r["metadata"]["file"] for r in dataset("repoapi")}
    header=re.compile(r"^# ([^\n]+)$",re.M)
    dest=D/"repo_native_inputs.jsonl.gz";tmp=dest.with_suffix(".tmp");seen=set()
    with gzip.open(tmp,"wt",compresslevel=2) as f:
        for shard in sorted((R/"air_rank_official").glob("repoapi_full_*.jsonl.gz")):
            project_files=None
            for r in records(shard):
                i=r["id"];repo=r["repo"];path=paths[i]
                if project_files is None:
                    base=ROOT/"air_source/air-repositories"/repo
                    project_files={p.relative_to(base).as_posix() for p in base.rglob("*.py")}
                assert path in project_files
                external=r["arms"]["air"].rsplit("\n'''\n# "+path+"\n",1)
                assert len(external)==2
                source=external[0].removeprefix("'''\n")
                serialized=header.sub(lambda m:"<|file_sep|>"+m[1] if m[1] in project_files else m[0],source)
                head=[repo_marker]+encode(repo+"\n")
                current=[file_marker]+encode(path+"\n")
                tail,cap,original=local[i]
                room=cap-len(head)-len(current)-len(tail)
                assert room>=0
                external=encode(serialized+"\n")
                ids=head+(external[-room:] if room else [])+current+tail
                assert len(ids)<=cap<=8000 and ids[-len(tail):]==tail and i not in seen
                seen.add(i)
                key=hashlib.sha256(json.dumps({"prompt_token_ids":ids},separators=(",",":")).encode()).hexdigest()
                f.write(json.dumps(dict(id=i,repo=repo,ids=ids,sha256=key,baseline_sha256=original),separators=(",",":"))+"\n")
    assert len(seen)==len(local)==1600
    tmp.replace(dest);print("Native repository inputs with unchanged local cursor",len(seen),flush=True)


def generate(engine,stage):
    from vllm import SamplingParams
    source=json.loads((R/"larger_panel_ids.json").read_text())["repoapi"]
    ids=set(source["dev"][:128] if stage=="pilot" else source[stage]) if stage!="full" else None
    subset="dev" if stage=="pilot" else stage
    folder=D/"native_repo_predictions";folder.mkdir(exist_ok=True)
    path=folder/("repoapi_"+subset+".jsonl")
    done={z["id"] for z in records(path)} if path.exists() else set()
    todo=[z for z in records(D/"repo_native_inputs.jsonl.gz") if z["id"] not in done and (ids is None or z["id"] in ids)]
    with path.open("a") as f:
        for j in range(0,len(todo),128):
            batch=todo[j:j+128]
            out=engine.generate([{"prompt_token_ids":r["ids"]} for r in batch],SamplingParams(temperature=0,max_tokens=48),use_tqdm=False)
            for x,r in zip(out,batch):
                v=x.outputs[0];assert x.prompt_token_ids==r["ids"] and len(v.token_ids)<=48
                f.write(json.dumps(dict(id=r["id"],repo=r["repo"],arm=ARM,text=v.text,sha256=r["sha256"],
                                        baseline_sha256=r["baseline_sha256"],input_tokens=len(r["ids"]),generated_tokens=len(v.token_ids)))+"\n")
            f.flush();print("Native repository headers",stage,j+len(batch),len(todo),flush=True)


def score_dev(stage):
    from air_trial_runner import summarize
    first=128 if stage=="pilot" else None
    baselines,base_rows=summarize("dev",{"repoapi":["long_local_native"]},T/"dev_eager",first)
    variants,test_rows=summarize("dev",{"repoapi":[ARM]},D/"native_repo_predictions",first)
    base={r["id"]:r for r in base_rows if r["policy"]=="repo_call"}
    test={r["id"]:r for r in test_rows if r["policy"]=="repo_call"}
    assert set(base)==set(test)
    predictions={r["id"]:r for r in records(T/"dev_eager/repoapi_dev.jsonl") if r["arm"]=="long_local_native"}
    for r in records(D/"native_repo_predictions/repoapi_dev.jsonl"):
        if r["id"] in test:assert r["baseline_sha256"]==predictions[r["id"]]["sha256"]
    result={"n":len(test),"base":baselines["repoapi"]["long_local_native/repo_call"],"candidate":variants["repoapi"][ARM+"/repo_call"]}
    for field in ("paper","benchmark"):
        delta=[test[i][field]-base[i][field] for i in test]
        result[field]={"wins":delta.count(1),"losses":delta.count(-1),"gain_pp":100*sum(delta)/len(delta)}
    (D/("repo_native_"+stage+"_scores.json")).write_text(json.dumps(result,indent=2))
    print(result,flush=True)
    return result

if __name__=="__main__":prepare()
