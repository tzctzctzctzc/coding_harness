"""Compare predicted first lines on a fixed manifest with paired repository bootstrap."""
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from prepare import ASSETS,RESULTS,load_jsonl

def norm(s):
    return s.strip()

def summarize(tag,model,methods,partial=False,limit=None,start=0):
    manifest=json.loads((RESULTS/"manifest.json").read_text())[tag]
    manifest=manifest[start:]
    if limit is not None:manifest=manifest[:limit]
    wanted=set(manifest)
    refs={r["metadata"]["task_id"]:(r["groundtruth"],r["metadata"]["repository"])
          for r in load_jsonl(ASSETS/"test.jsonl") if r["metadata"]["task_id"] in wanted}
    preds={}
    for mode in methods:
        path=RESULTS/f"{tag}_{model}_{mode}_n1.jsonl"
        rows=load_jsonl(path)
        if len({r["id"] for r in rows})!=len(rows):raise ValueError("duplicate "+mode)
        preds[mode]={r["id"]:norm((r["predictions"][0].splitlines() or [""])[0]) for r in rows}
    ids=[i for i in manifest if all(i in preds[m] for m in methods)]
    if not partial and len(ids)!=len(manifest):raise ValueError((len(ids),len(manifest)))
    stats={}
    flags={}
    for m in methods:
        flags[m]=[int(preds[m][i]==norm(refs[i][0])) for i in ids]
        def member(s):
            match=re.match(r"[A-Za-z_]\w*",s);return match.group() if match else ""
        match=sum(bool(member(preds[m][i])) and member(preds[m][i])==member(norm(refs[i][0])) for i in ids)
        # RLCoder's single-line scorer also strips both comment markers.
        strip_comments=lambda s:re.sub(r"//.*","",re.sub(r"#.*","",s)).strip()
        stripped=sum(strip_comments(preds[m][i])==strip_comments(refs[i][0]) for i in ids)
        stats[m]={"correct":sum(flags[m]),"em":round(100*sum(flags[m])/max(1,len(ids)),2),"member_correct":match,"comment_stripped_correct":stripped}
    pairs={}
    if not partial:
        for m in methods[1:]:
            primary=methods[0]
            dif=[b-a for a,b in zip(flags[primary],flags[m])]
            groups=defaultdict(list)
            for i,d in zip(ids,dif):groups[refs[i][1]].append(d)
            cells=[(sum(v),len(v)) for v in groups.values()]
            randomizer=random.Random(619)
            draws=[]
            for _ in range(3000):
                sample=randomizer.choices(cells,k=len(cells))
                draws.append(100*sum(x[0] for x in sample)/sum(x[1] for x in sample))
            draws.sort()
            pairs[m]={"baseline":primary,"gained":dif.count(1),"lost":dif.count(-1),"delta_pp":round(100*sum(dif)/len(ids),2),"cluster_ci95":[round(draws[75],2),round(draws[2924],2)]}
    obj={"split":tag,"model":model,"n":len(ids),"repositories":len({refs[i][1] for i in ids}),"metrics":stats,"paired":pairs}
    if not partial:
        label=f"_from{start}" if start else ""
        if limit is not None:label+=f"_first{limit}"
        path=RESULTS/f"{tag}_{model}_vs_{methods[0]}{label}_summary.json"
        path.write_text(json.dumps(obj,indent=2))
    return obj
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("model");p.add_argument("methods");p.add_argument("--partial",action="store_true");p.add_argument("--limit",type=int);p.add_argument("--start",type=int,default=0)
    a=p.parse_args();print(json.dumps(summarize(a.tag,a.model,a.methods.split(","),a.partial,a.limit,a.start),ensure_ascii=False))

