"""Measure whether the correct receiver member appears in the actual frozen cross-file input."""
from collections import defaultdict
import gzip
import json
import re
from air_chunks import ROOT, dataset
from air_score import score

RESULTS = ROOT / "results"
ARMS = ("native_air", "native_joint", "source_native")

def prepare():
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(ROOT / "assets/Qwen2.5-Coder-7B/tokenizer.json"))
    prefix = tokenizer.token_to_id("<|fim_prefix|>")
    separator = tokenizer.token_to_id("<|file_sep|>")
    rows = dataset("cceval")
    symbols = {}
    for r in rows:
        m = r["metadata"]
        name = re.match(r"\s*([a-zA-Z_]\w*)", r["groundtruth"])
        if r["prompt"].rstrip().endswith(".") and name:
            path = tokenizer.encode(m["file"]+"\n", add_special_tokens=False).ids
            pattern = re.compile(r"(?<!\w)"+re.escape(name[1])+r"(?!\w)")
            symbols[m["task_id"]] = ([separator, *path], pattern)
    presence = defaultdict(dict)
    with gzip.open(RESULTS / "air_replay_full.jsonl.gz","rt") as stream:
        for p in map(json.loads, stream):
            for tag, tid, arm, _, _ in p["assignments"]:
                if tag!="cceval" or tid not in symbols or arm not in ARMS:
                    continue
                ids = p["prompt"]["prompt_token_ids"]
                head, pattern = symbols[tid]
                offset = next(i-len(head) for i in range(len(ids)-1,len(head)-1,-1)
                              if ids[i]==prefix and ids[i-len(head):i]==head)
                external = tokenizer.decode(ids[:offset], skip_special_tokens=False)
                # Exclude file headers and the repository name from the lexical match.
                bodies = (part.partition("\n")[2] for part in external.split("<|file_sep|>"))
                presence[tid][arm] = any(pattern.search(body) for body in bodies)
    assert presence and all(set(d)==set(ARMS) for d in presence.values())
    (RESULTS / "air_cross_symbol_presence.json").write_text(json.dumps(presence))
    print("audited frozen member-completion prompts",len(presence),flush=True)

def summarize():
    presence = json.loads((RESULTS / "air_cross_symbol_presence.json").read_text())
    gt = {r["metadata"]["task_id"]:r["groundtruth"] for r in dataset("cceval")}
    panels = json.loads((RESULTS / "larger_panel_ids.json").read_text())["cceval"]
    fresh = set(gt)-set(panels["dev"])-set(panels["confirm"])
    out = {}
    for split in ("confirm", "full", "fresh"):
        stage = "full" if split=="fresh" else split
        labels = defaultdict(dict)
        with (RESULTS / f"air_predictions/cceval_{stage}.jsonl").open() as stream:
            for r in map(json.loads,stream):
                tid, arm = r["id"],r["arm"]
                if tid in presence and arm in ARMS and (split!="fresh" or tid in fresh):
                    labels[tid][arm] = score(gt[tid],r["text"])
        assert labels and all(set(d)==set(ARMS) for d in labels.values())
        out[split]={}
        for base, method in ((ARMS[0], ARMS[1]), (ARMS[1], ARMS[2]), (ARMS[0], ARMS[2])):
            groups=defaultdict(lambda:dict(n=0,baseline_correct=0,method_correct=0,wins=0,losses=0))
            for tid, lab in labels.items():
                label = ("present" if presence[tid][base] else "absent")+" -> "+("present" if presence[tid][method] else "absent")
                g=groups[label]; a,b=lab[base],lab[method]
                g["n"]+=1;g["baseline_correct"]+=a;g["method_correct"]+=b
                g["wins"]+=int(a<b);g["losses"]+=int(a>b)
            out[split][base+" -> "+method]=groups
    (RESULTS / "air_cross_symbol_outcomes.json").write_text(json.dumps(out,indent=2))

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["prepare","summarize"])
    prepare() if p.parse_args().stage=="prepare" else summarize()
