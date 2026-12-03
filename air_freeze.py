"""Select on development pairs only, and commit the same model choices for confirmation and full evaluation."""
import argparse
import hashlib
import json
from collections import defaultdict
from air_score import score
from air_chunks import ROOT,dataset
R=ROOT/"results"
CONTROL={"air":"air","typed_air":"air","cursor_air":"air","native_air":"air","compact_fim_air":"air",
         "evidence":"air","gate":"air","boundary":"air","copy_air":"air","compact_plain_air":"air",
         "compact_plain_joint":"compact_plain_air","compact_fim_joint":"matched_compact_air","matched_compact_air":"air","typed_fim_joint":"compact_fim_joint",
         "witness_fim":"compact_fim_joint","typed_witness_fim":"witness_fim","analogy_fim":"compact_fim_joint",
         "cursor_joint":"cursor_air","typed_cursor_joint":"cursor_joint","native_joint":"native_air","source_native":"native_joint",
         "copy_boundary":"boundary","analogy_boundary":"boundary","small_receiver":"compact_fim_joint",
         "resolved_source":"resolved_source_control","resolved_source_control":"air",
         "restore_long":"air","reuse_or_restore":"restore_long"}
def read(path):
    return json.loads(path.read_text())
def write(name,object):
    path=R/name;data=json.dumps(object,indent=2,sort_keys=True)
    if path.exists() and path.read_text()!=data:raise ValueError(("selection already frozen",path))
    if not path.exists():
        tmp=path.with_suffix(".tmp");tmp.write_text(data);tmp.replace(path)
def order(items):
    return list(dict.fromkeys(items))
def scores(tag,pilot):
    ds={r["metadata"]["task_id"]:r for r in dataset(tag)}
    panel=read(R/"larger_panel_ids.json")[tag]["dev"]
    ids=set(panel[:128] if pilot else panel)
    if tag=="cceval":ids-=set(read(R/"air_source_validation.json")["missing_tasks"])
    out=defaultdict(dict)
    with (R/f"air_predictions/{tag}_dev.jsonl").open() as f:
        for l in f:
            r=json.loads(l);tid=r["id"]
            if tid in ids:out[r["arm"]][tid]=(score(ds[tid]["groundtruth"],r["text"]),r["input_tokens"])
    return {arm:dict(correct=sum(v[0] for v in vals.values()),n=len(ids),tokens=sum(v[1] for v in vals.values())/len(ids))
            for arm,vals in out.items() if set(vals)==ids}
def ranking(stats,options):
    return sorted(options,key=lambda arm:(-stats[arm]["correct"],stats[arm]["tokens"],arm))
def expand():
    short=read(R/"air_supplement_selection.json");selection={};record={}
    for tag in ("cceval","repoapi"):
        s=scores(tag,True);required=short[tag]
        if any(x not in s for x in required):raise ValueError(("unfinished development pilot",tag,[x for x in required if x not in s]))
        if tag=="repoapi":selection[tag]=order(required+["air","boundary","compact_fim_air","matched_compact_air","restore_long","reuse_or_restore"])
        else:
            comparisons=["air","typed_air","cursor_air","native_air","compact_fim_air","matched_compact_air","compact_fim_joint"]
            options=[x for x in required if x not in comparisons]
            shortlisted=ranking(s,options)[:2]
            selection[tag]=order(comparisons+shortlisted+[CONTROL[x] for x in shortlisted]+["small_receiver"])
            if "source_native" in shortlisted:selection[tag]+= ["resolved_source","resolved_source_control"]
        record[tag]={"pilot":s,"expanded":selection[tag]}
    write("air_development_screen.json",record)
    write("air_expanded_selection.json",selection)
def freeze():
    record={};evaluation={}
    for tag in ("cceval","repoapi"):
        s=scores(tag,False);required=read(R/"air_expanded_selection.json")[tag]
        if any(a not in s for a in required):raise ValueError(("unfinished expanded dev",tag))
        controls=["air","compact_fim_air","matched_compact_air","cursor_air","native_air","resolved_source_control"] if tag=="cceval" else ["air","compact_plain_air","compact_fim_air","matched_compact_air"]
        options=[a for a in s if a not in controls and CONTROL.get(a,"air") in s]
        winner=ranking(s,options)[0]
        best_control=ranking(s,[a for a in controls if a in s])[0]
        rows=["air",best_control,winner]
        c=winner
        while c!="air":
            c=CONTROL[c];rows.append(c)
        evaluation[tag]=order(rows)
        record[tag]=dict(development=s,primary=winner,matched_control=CONTROL[winner],strongest_control=best_control,
                         arms=evaluation[tag])
    write("air_frozen_methods.json",record)
    write("air_confirm_selection.json",evaluation);write("air_full_selection.json",evaluation)
    print("frozen development choices",json.dumps({k:(v["primary"],v["arms"]) for k,v in record.items()}))
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=["expand","freeze"])
    args=parser.parse_args();expand() if args.stage=="expand" else freeze()
