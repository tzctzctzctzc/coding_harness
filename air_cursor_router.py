"""Measure whether observable cursor features predict which single prompt to run, by held-out repo."""
from collections import defaultdict
import json
import re
from pathlib import Path
from air_chunks import ROOT,dataset
from air_trial_runner import summarize
R=ROOT/"results"

def features(left,known):
    rows=[s for s in left.splitlines() if s.strip()]
    last=rows[-1].strip() if rows else ""
    out={"ends_in_dot":last.endswith("."),"method_receiver":bool(re.search(r"\b(?:self|cls)\.\w*\.$",last)),
         "open_block":last.endswith(":"),"comment_or_doc":last.startswith(("#",'"""',"'''")) or last.endswith(('"""',"'''")),
         "last_line_call":"(" in last,"assignment":"=" in last,"contains_self_in_last_four":"self." in "\n".join(rows[-4:]),
         "declaration_nearby":any(x.lstrip().startswith(("def ","async def ","class ")) for x in rows[-5:])}
    for n in (32,128,512):out["visible_lines_ge_"+str(n)]=len(rows)>=n
    for n in (1,8,32):out["members_ge_"+str(n)]=known>=n
    return out
def fit(ids,features,labels,fixed):
    def best_arm(group):
        return max(fixed,key=lambda a:(sum(sum(labels[i][a]) for i in group),a==fixed[0],a))
    best=best_arm(ids);baseline=(sum(sum(labels[i][best]) for i in ids),None,best,best)
    found=baseline
    for k in features[ids[0]]:
        on=[i for i in ids if features[i][k]];off=[i for i in ids if not features[i][k]]
        if min(len(on),len(off))<32:continue
        a=best_arm(off);b=best_arm(on);v=sum(sum(labels[i][a]) for i in off)+sum(sum(labels[i][b]) for i in on)
        if v>found[0]+(2 if found[1] is None else 0):found=(v,k,a,b)
    return found[1:]
def run():
    location=R/"air_predictions"
    methods={"cceval":["source_native","native_joint","native_air","compact_fim_joint"],"repoapi":["boundary","air","compact_fim_joint","compact_plain_joint"]}
    _,raw=summarize("dev",methods,location)
    stat={r["id"]:len(r["members"]) for r in map(json.loads,(R/"air_static_dev.jsonl").read_text().splitlines())}
    result={}
    for tag in methods:
        data={r["metadata"]["task_id"]:r for r in dataset(tag)}
        labels=defaultdict(dict)
        for r in raw:
            if r["tag"]==tag:
                labels[r["id"]][r["arm"]+"/"+r["policy"]]=(r["paper"],r["benchmark"])
        ids=sorted(labels);baseline="source_native/raw" if tag=="cceval" else "boundary/repo_call"
        fixed=[baseline]+sorted(set(labels[ids[0]])-{baseline})
        feats={i:features(data[i]["prompt"],stat.get(i,0)) for i in ids}
        repos={i:data[i]["metadata"]["repository"] for i in ids}
        folds={};baseline_total=[0,0];routed=[0,0]
        for repo in sorted(set(repos.values())):
            train=[i for i in ids if repos[i]!=repo];test=[i for i in ids if repos[i]==repo]
            split,off,on=fit(train,feats,labels,fixed)
            folds[repo]=[split,off,on]
            for i in test:
                chosen=on if split and feats[i][split] else off
                for j in range(2):routed[j]+=labels[i][chosen][j];baseline_total[j]+=labels[i][baseline][j]
        res=dict(n=len(ids),cross_validated=routed,constant=baseline_total,full_development_rule=fit(ids,feats,labels,fixed),folds=folds)
        result[tag]=res;print(tag,{k:v for k,v in res.items() if k!="folds"},flush=True)
    (R/"air_cursor_router_dev.json").write_text(json.dumps(result,indent=2))
if __name__=="__main__":run()
