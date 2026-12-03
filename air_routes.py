"""One pass per completion, choosing its prompt from observable receiver, clone, and prefix features."""
import gzip
import json
from air_chunks import ROOT
R=ROOT/"results"

ROUTES={
    "small_receiver":{"cceval":("typed_fim_joint","compact_fim_joint")},
    "resolved_source":{"cceval":("source_native","compact_fim_joint")},
    "resolved_source_control":{"cceval":("native_joint","matched_compact_air")},
    "restore_long":{"repoapi":("boundary","air")},
    "reuse_or_restore":{"repoapi":("copy_boundary","boundary","air")},
}
def dependencies(tag,arms):
    return list(dict.fromkeys(b for a in arms for b in ROUTES.get(a,{}).get(tag,(a,))))
def choices(tag,split,arms):
    routes=[a for a in arms if a in ROUTES]
    if not routes:return {}
    rankdir=R/"air_rank_official"
    meta={}
    for path in rankdir.glob(f"{tag}_{split}_*.jsonl.gz"):
        with gzip.open(path,"rt") as f:
            for x in map(json.loads,f):meta[x["id"]]=x["meta"]
    lengths={}
    if tag=="cceval":
        with (R/f"air_static_{split}.jsonl").open() as f:
            for x in map(json.loads,f):lengths[x["id"]]=len(x["members"])
    anchors={}
    if tag=="repoapi":
        with (R/f"air_witness_{split}.jsonl").open() as f:
            for x in map(json.loads,f):anchors[x["id"]]=bool(x["copy"])
    selected={}
    for i,m in meta.items():
        if tag=="cceval":
            small=0<lengths.get(i,0)<=8;resolved=lengths.get(i,0)>0
            decisions=dict(small_receiver="typed_fim_joint" if small else "compact_fim_joint",
                resolved_source="source_native" if resolved else "compact_fim_joint",
                resolved_source_control="native_joint" if resolved else "matched_compact_air")
        else:
            long=m["original_local"]-m["local_tokens"]>=800
            adapt="boundary" if long else "air"
            decisions=dict(restore_long=adapt,reuse_or_restore="copy_boundary" if anchors.get(i) else adapt)
        selected[i]={a:decisions[a] for a in routes}
    return selected
