"""Match a completion's quote and line-break style to observable code in the current file."""
import argparse
import io
import json
import re
import tokenize
from collections import Counter
from prepare import ASSETS, RESULTS, load_jsonl

STRING = re.compile(r"""(?<![\w'"\\])(?P<q>["'])(?P<s>[^"'\\\r\n]{0,180})(?P=q)(?!["'])""")
MEMBER = re.compile(r"^(\s*[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*\(")


def quote_style(left, candidate):
    counts=Counter(m["q"] for m in STRING.finditer(left))
    if sum(counts.values())<8:
        return candidate
    quote,support=counts.most_common(1)[0]
    if support<.9*sum(counts.values()):
        return candidate
    prefix=left.split("\n")[-1]
    source=prefix+candidate
    replacements=[]
    try:
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            m=STRING.fullmatch(token.string)
            if token.type == tokenize.STRING and m and token.start[0]==1 and token.start[1]>=len(prefix):
                replacements.append((token.start[1]-len(prefix),token.end[1]-len(prefix),quote+m["s"]+quote))
    except (tokenize.TokenError,IndentationError):
        pass
    for start,end,value in reversed(replacements):
        candidate=candidate[:start]+value+candidate[end:]
    return candidate


def wrap_style(left, candidate):
    match=MEMBER.match(candidate)
    if not match or candidate.rstrip().endswith("("):
        return candidate
    member=match[1].split(".")[-1].strip()
    call=re.compile(r"\."+re.escape(member)+r"\s*\(")
    lines=left.split("\n")
    prior=[s for s in lines[:-1] if call.search(s) and not s.lstrip().startswith("#")]
    wrapped=sum(s.rstrip().endswith("(") for s in prior)
    current=len(lines[-1]+candidate)
    if len(prior)>=2 and wrapped==len(prior) and (current>=80 or candidate.count(",")>=2):
        return candidate[:match.end()]
    return candidate


def run(split):
    src="chosen_wide" if split=="dev" else "baseline_budget_only_anchor"
    rows=load_jsonl(RESULTS/f"panel_cceval_{split}_{src}.jsonl")
    refs={r["metadata"]["task_id"]:r["prompt"] for r in load_jsonl(ASSETS/"test.jsonl")}
    dest=RESULTS/f"panel_cceval_{split}_style.jsonl"
    changed=Counter()
    with dest.open("w") as f:
        for r in rows:
            left=refs[r["id"]]; a=r["predictions"]["anchor"]
            q=quote_style(left,a); w=wrap_style(left,a)
            pred=dict(anchor=a,quotes=q,wrapping=w,combined=wrap_style(left,q))
            changed.update(k for k,v in pred.items() if v!=a)
            f.write(json.dumps(dict(id=r["id"],repo=r["repo"],predictions=pred))+"\n")
    print(split,dict(changed),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split");run(p.parse_args().split)

