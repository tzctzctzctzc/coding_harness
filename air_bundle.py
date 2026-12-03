"""Build a portable evidence ZIP, or verify its task-level scores using only Python's standard library."""
import argparse
import ast
import collections
import gzip
import hashlib
import json
from pathlib import Path
import zipfile

SCORER_SHA="255d781d44e2815804e8df38cac17c34479f40514db700df502c4c4e0133cb41"

def jsonlines(data):
    return [json.loads(l) for l in data.splitlines() if l.strip()]

def build(target):
    from air_chunks import ROOT,STAGE,dataset
    root=ROOT/"results"
    temp=target.with_suffix(".tmp")
    with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        z.write(__file__,"air_bundle.py")
        z.write(STAGE/"AIRCoder/src/evaluation.py","upstream/evaluation.py")
        for name in ("air_study","air_routes","air_chunks","air_rank","air_native","air_compact",
                     "air_equal_compact","air_types","air_witness","air_analogy","air_score",
                     "air_freeze","air_compare","air_results","air_benchmark_score","air_dependencies",
                     "air_missing","air_diagnose","air_upstream_decode","air_followthrough",
                     "air_next_stage","air_run_manifest","anchor","api_context","pack_prompts","prepare",
                     "static_candidates","air_finish","air_line_ablation","air_symbol_coverage",
                     "air_official_continue","air_official_eval","air_official_rival","air_official_previous",
                     "air_trial_runner","air_selected_harness","air_resume_main","air_finish_dual","air_prefix_gain","air_paper_priority"):
            z.write(ROOT/(name+".py"),"experiment/"+name+".py")
        for stage in ("dev","confirm","full"):
            p=root/f"air_static_{stage}.jsonl"
            z.write(p,"receiver_members/"+p.name)
        for p in sorted((root/"air_benchmark_sources").glob("*.py")):
            z.write(p,"benchmark_scorers/"+p.name)
        for split in ("confirm","full"):
            p=root/f"air_benchmark_em_{split}.json"
            if p.exists():z.write(p,p.name)
        ablation=root/"air_line_ablation_dev.json"
        if ablation.exists():
            z.write(ablation,ablation.name)
            z.write(root/"air_line_ablation/repoapi_dev.jsonl","line_ablation/repoapi_dev.jsonl")
        for name in ["air_frozen_methods","air_final_results","air_frozen_mechanism","air_run_manifest",
                     "air_source_validation","air_source_parity","air_cursor_audit","air_upstream_parity",
                     "air_confirm_selection","air_full_selection","larger_panel_ids",
                     "air_cross_symbol_presence","air_cross_symbol_outcomes"]:
            z.write(root/(name+".json"),name+".json")
        audit=root/"air_upstream_decode_audit.json"
        if audit.exists():z.write(audit,audit.name)
        p=root/"air_missing_fallback_predictions.jsonl";z.write(p,p.name)
        for p in root.glob("*_air_files.json"):z.write(p,"weights/"+p.name)
        for tag in ("cceval","repoapi"):
            refs=[dict(id=r["metadata"]["task_id"],repo=r["metadata"]["repository"],groundtruth=r["groundtruth"]) for r in dataset(tag)]
            z.writestr("references/"+tag+".jsonl","".join(json.dumps(r)+"\n" for r in refs))
            for stage in ("dev","confirm","full"):
                p=root/"air_predictions"/(tag+"_"+stage+".jsonl");z.write(p,"predictions/"+p.name)
        for stage in ("confirm","full"):
            path=root/f"air_replay_{stage}.jsonl.gz"
            z.write(path,path.name,compress_type=zipfile.ZIP_STORED)
    verify(temp);temp.replace(target)

def verify(path):
    with zipfile.ZipFile(path) as z:
        raw=z.read("upstream/evaluation.py")
        if hashlib.sha256(raw).hexdigest()!=SCORER_SHA:raise ValueError("unexpected upstream scorer")
        method=next(item for item in ast.parse(raw).body if isinstance(item,ast.FunctionDef) and item.name=="compute_EM")
        scope={};exec(compile(ast.Module(body=[method],type_ignores=[]),"upstream/evaluation.py","exec"),scope)
        em=scope["compute_EM"];methods=json.loads(z.read("air_frozen_methods.json"));final=json.loads(z.read("air_final_results.json"))
        missing={r["id"]:r for r in jsonlines(z.read("air_missing_fallback_predictions.jsonl"))}
        plan=json.loads(z.read("larger_panel_ids.json"))
        for stage in ("confirm","full"):
            prompt_hashes={}
            with z.open("air_replay_"+stage+".jsonl.gz") as packed,gzip.GzipFile(fileobj=packed) as f:
                for line in f:
                    e=json.loads(line);prompt=e["prompt"]
                    flat=prompt if isinstance(prompt,str) else json.dumps(prompt,separators=(",",":"))
                    combined=(e["regex"]+"\0" if e["regex"] else "")+flat
                    assert hashlib.sha256(combined.encode()).hexdigest()==e["sha256"]
                    for tag,tid,arm,repo,selected in e["assignments"]:
                        key=(tag,tid,arm)
                        assert key not in prompt_hashes
                        prompt_hashes[key]=(e["sha256"],repo,selected,e["input_tokens"])
            for tag,m in methods.items():
                refs={v["id"]:v for v in jsonlines(z.read("references/"+tag+".jsonl"))}
                fullids=set(refs) if stage=="full" else set(plan[tag]["confirm"])
                absent=set(missing)&fullids if tag=="cceval" else set()
                selected=fullids-absent
                rows=jsonlines(z.read(f"predictions/{tag}_{stage}.jsonl"))
                paired=collections.defaultdict(dict)
                for r in rows:
                    tid,arm=r["id"],r["arm"];key=(tag,tid,arm)
                    assert r["repo"]==refs[tid]["repo"] and arm not in paired[tid]
                    assert prompt_hashes.pop(key)==(r["sha256"],r["repo"],r.get("selected_arm",arm),r["input_tokens"])
                    assert r["execution"]=="upstream"
                    assert r["engine_input_tokens"]==r["input_tokens"]<=8000
                    assert 0<=r["generated_tokens"]<=48
                    paired[tid][arm]=em(refs[tid]["groundtruth"],r["text"])
                assert set(paired)==selected and all(set(d)==set(m["arms"]) for d in paired.values())
                winner=m["primary"];correct=sum(d[winner] for d in paired.values())
                for ctrl in m["arms"]:
                    if ctrl==winner:continue
                    record=final[tag]["split"][stage][ctrl];base=sum(d[ctrl] for d in paired.values())
                    assert (record["n"],record["correct"],record["baseline"])==(len(selected),correct,base)
                    assert record["wins"]==sum(d[winner]>d[ctrl] for d in paired.values())
                    assert record["losses"]==sum(d[winner]<d[ctrl] for d in paired.values())
                if stage=="full":
                    assert all(missing[i]["execution"]=="upstream" and missing[i]["output_tokens"]<=48 for i in absent)
                    extra=sum(em(refs[i]["groundtruth"],missing[i]["text"]) for i in absent)
                    assert correct+extra==final[tag]["full_including_shared_fallback"]["method_correct"]
                print(stage,tag,winner,correct,"/",len(selected),flush=True)
            assert not prompt_hashes

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["build","verify"]);p.add_argument("zip_path",type=Path)
    args=p.parse_args();(build if args.action=="build" else verify)(args.zip_path)
