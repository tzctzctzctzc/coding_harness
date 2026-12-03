"""Test whether repository call shapes can select a better completion on held-out projects."""
import argparse
import ast
from collections import Counter, defaultdict
from functools import lru_cache
import keyword
import math
import re
import warnings
from zipfile import ZipFile

import numpy as np
from sklearn.linear_model import LogisticRegression

from air_binding_consensus import representation
from air_chunks import STAGE
from air_multimodel_table1 import references, rows, write_json
from air_output_policy import variants
from air_prefix_recovery import model_drafts
from air_score import score
from air_table1 import RESULTS, read
from air_verify_multimodel_table1 import load_definitions


def name(node):
    if isinstance(node, ast.Attribute):
        return node.attr
    return node.id if isinstance(node, ast.Name) else ""


def form(node):
    return (len(node.args), tuple(kw.arg or "**" for kw in node.keywords))


def count_calls(tree):
    counts = Counter()
    if tree:
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and name(n.func):
                base = name(n.func)
                shape = form(n)
                counts[base] += 1
                counts[base, shape] += 1
                if isinstance(n.func, ast.Attribute):
                    counts[name(n.func.value), base, shape] += 1
    return counts


def parse(source):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return ast.parse(source)
        except (SyntaxError, ValueError, RecursionError):
            return None


def visible_index(repos):
    full = defaultdict(Counter)
    files = {}
    with ZipFile(STAGE / "air_repoeval_official.zip") as archive:
        for entry in archive.namelist():
            if not entry.endswith(".py") or entry.endswith("/config_batch_dict.py"):
                continue
            repo, path = entry.split("/", 1)
            if repo in repos:
                calls = count_calls(parse(archive.read(entry).decode("utf8", errors="replace")))
                full[repo].update(calls)
                files[repo, path] = calls
    return full, files


@lru_cache(maxsize=25000)
def statement(text):
    first, tokens, binding, _ = representation(text, False)
    tree = parse(first)
    calls = [x for x in ast.walk(tree) if isinstance(x, ast.Call)] if tree else []
    return first, tokens, binding, calls


def attributes(text, evidence, prefix, known):
    first, tokens, binding, calls = statement(text)
    recent = set(re.findall(r"[A-Za-z_]\w*", prefix[-3200:]))
    identifiers = {t for t in tokens if t.isidentifier() and not keyword.iskeyword(t)}
    root = calls[0] if calls else None
    callee = name(root.func) if root else binding
    seen = evidence(callee)
    matched = evidence((callee, form(root))) if root else 0
    qualified = evidence((name(root.func.value), callee, form(root))) if root and isinstance(root.func, ast.Attribute) else 0
    return [bool(calls), bool(callee in known), callee in recent, min(len(tokens), 55)/55,
            bool(first and first.startswith("#")), bool(identifiers) and len(identifiers & recent)/len(identifiers),
            min(math.log1p(seen), 7)/7, min(math.log1p(matched), 7)/7,
            matched/(1+seen), min(math.log1p(qualified), 6)/6, min(len(calls), 4)/4]


def load_choices(model, ids, views):
    old = model_drafts(model, "repoapi")
    options = {i: [old[i][0], old[i][1]] for i in ids}
    if views == "all":
        extra = defaultdict(dict)
        for directory in ("air_repo_layout_iteration", "air_repo_call_witness"):
            for item in rows(RESULTS/directory/model/"predictions.jsonl"):
                if item["id"] in options:
                    extra[item["id"]][item["arm"]] = item["text"]
        for i in options:
            options[i].extend(extra[i][a] for a in ("plain","short_plain","aligned_calls"))
    return options


def collect(ids, models, views):
    data = references("repoapi")
    definitions = load_definitions()
    full, files = visible_index({data[i]["metadata"]["repository"] for i in ids})
    opts = {m:load_choices(m, ids, views) for m in models}
    output = {}
    origin = Counter()
    for i in ids:
        ref = data[i]
        m = ref["metadata"]
        repo, path = m["repository"], m["file"]
        permitted = {k for k,paths in definitions[repo].items() if paths-{path}}
        local = count_calls(parse(ref["prompt"]))
        denied = files.get((repo, path), Counter())
        def evidence(k):
            return full[repo][k]-denied[k]+local[k]
        for model in models:
            candidates = [variants(t,ref["prompt"],path,definitions[repo],"",None)["repo_call"] for t in opts[model][i]]
            values = [statement(t) for t in candidates]
            unique = {}
            for j,(rep, tokens, binding, _) in enumerate(values):
                # Different generated continuations may share the same first complete statement.
                # Retain the actual returned text so multiline EM is scored exactly.
                first_key = tuple(t.strip() for t in candidates[j].splitlines() if t.strip())
                if first_key in unique:
                    continue
                feat = [j==0, sum(v[0]==rep for v in values)/len(values),
                        sum(v[2]==binding for v in values)/len(values)]
                feat += attributes(candidates[j],evidence,ref["prompt"],permitted)
                unique[first_key] = (j,np.array(feat,dtype=float),score(ref["groundtruth"],candidates[j]))
            output[model,i] = list(unique.values())
            origin[i] = repo
    return output, origin


def fit(records, use_shapes=True):
    features, labels, weights = [],[],[]
    for options in records:
        pairs = [(a,b) for _,a,y in options if y for _,b,z in options if not z]
        for pos,neg in pairs:
            features.extend([pos-neg,neg-pos])
            labels.extend([1,0])
            weights.extend([1/len(pairs)]*2)
    features=np.array(features)
    # A matched ranker sees the same candidates, local code, parser and agreement.
    # Only cross-file declaration and repository use counts are ablated.
    visible=np.ones(features.shape[1],dtype=bool)
    if not use_shapes:
        visible[[4,9,10,11,12]]=False
    fitted=np.zeros(features.shape[1])
    fitted[visible]=LogisticRegression(C=.5,fit_intercept=False,solver="liblinear",random_state=7).fit(
        features[:,visible],labels,sample_weight=weights).coef_[0]
    return fitted


def evaluate(records, origin, coefficients, ids):
    sums = defaultdict(Counter)
    for (m,i),opts in records.items():
        if i not in ids:
            continue
        rank = [float(a @ coefficients) for _,a,_ in opts]
        which = max(range(len(opts)),key=rank.__getitem__)
        base, result = opts[0][2], opts[which][2]
        sums[m].update(n=1,baseline=base,ranked=result,wins=int(result>base),losses=int(result<base),
                       changed=int(which!=0),oracle=max(r[2] for r in opts))
    return sums


def run(views):
    models = list(read("air_unified_table.json")["table"])
    split = read("larger_panel_ids.json")["repoapi"]
    ids = split["dev"]
    if views == "two":
        ids = list(references("repoapi"))
    records, origin = collect(ids, models, views)
    development = set(split["dev"])
    sums = defaultdict(Counter)
    for repo in {origin[i] for i in development}:
        test = {i for i in development if origin[i]==repo}
        coefficients = fit(o for (_,i),o in records.items() if i in development-test)
        for m,s in evaluate(records,origin,coefficients,test).items():
            sums[m].update(s)
    trained = fit(o for (_,i),o in records.items() if i in development)
    summary = dict(development_leave_project_out=sums,coefficients=trained.tolist())
    if views=="two":
        confirmation = set(split["confirm"])
        assert not {origin[i] for i in confirmation}&{origin[i] for i in development}
        summary["confirmation"] = evaluate(records,origin,trained,confirmation)
        full_development_repos={origin[i] for i in development}
        outside={i for i in ids if origin[i] not in full_development_repos}
        local_only=fit((o for (_,i),o in records.items() if i in development),use_shapes=False)
        for key,subset in (("full",set(ids)),("outside_development_repos",outside),("confirmation",confirmation)):
            summary[key]=evaluate(records,origin,trained,subset)
            summary[key+"_without_repository_support"]=evaluate(records,origin,local_only,subset)
    write_json(RESULTS/f"air_call_shape_rank_{views}.json",summary)
    print(views,[(m,dict(s)) for m,s in sums.items()])
    if "confirmation" in summary:
        print("confirmation",[(m,dict(s)) for m,s in summary["confirmation"].items()])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("views",choices=("two","all"))
    run(p.parse_args().views)
