"""Independently verify reported Table 1 metrics from predictions and the released repository archive."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from air_chunks import STAGE
from air_multimodel_table1 import ARMS, EXPECTED, TAGS, references, rows
from air_output_policy import DECL, variants
from air_table1 import UPSTREAM, read, scorer
from air_weights import digest


def load_definitions():
    archive = STAGE / "air_repoeval_official.zip"
    expected = read("air_run_manifest.json")["data"]["repoeval_api"]["source_zip_sha256"]
    assert digest(archive) == expected
    groups = defaultdict(lambda: defaultdict(set))
    with ZipFile(archive) as source:
        for name in source.namelist():
            if not name.endswith(".py") or name.endswith("/config_batch_dict.py"):
                continue
            repo, file = name.split("/",1)
            text = source.read(name).decode("utf8",errors="replace").replace("\r\n","\n")
            for key in DECL.findall(text):
                groups[repo][key].add(file)
    return groups


def verify(predictions, report):
    saved = json.loads(report.read_text(encoding="utf8"))
    fingerprint = read("air_run_manifest.json")["author_sources"]["evaluation.py"]
    assert saved["scorer_sha256"] == fingerprint
    score = scorer(fingerprint)
    defs = load_definitions()
    panels = read("larger_panel_ids.json")
    groups = defaultdict(dict)
    for row in rows(predictions):
        tag,tid,arm = (row[k] for k in ("tag","id","arm"))
        assert tag in TAGS and arm in ARMS and (tid,arm) not in groups[tag]
        assert 0 < row["input_tokens"] <= 8000 and 0 <= row["generated_tokens"] <= 48
        groups[tag][tid,arm] = row
    inspected = {}
    for tag,s in saved["results"].items():
        refs = references(tag)
        phase = saved["phase"]
        subset = set(refs if phase=="full" else panels[tag]["dev" if phase=="development" else "confirm"])
        assert len(subset) == s["n"]
        if phase=="full":
            assert len(groups[tag]) == EXPECTED[tag]*2
        labels, columns = {}, defaultdict(list)
        for tid in subset:
            ref = refs[tid]
            m = ref["metadata"]
            for arm in ARMS:
                row = groups[tag][tid,arm]
                assert row["repo"] == m["repository"]
                text = row["text"]
                choices = [("raw",text)]
                if tag=="repoapi":
                    # The extraction path uses source declarations and generated text.
                    # Its tokenizer-dependent copy rule is unused with an empty witness.
                    call = variants(text,ref["prompt"],m["file"],defs[row["repo"]],"",None)["repo_call"]
                    choices.append(("repo_call",call))
                for policy,pred in choices:
                    name = arm+"/"+policy
                    goal = ref["groundtruth"]
                    values = (score["compute_EM"](goal,pred),score["compute_ES"](goal,pred),
                              *score["compute_identifier_match"](pred,goal))
                    columns[name].append(values)
                    labels[tid,name] = values[0]
            a,b=(groups[tag][tid,k] for k in ARMS)
            assert a["fallback"] == b["fallback"]
            if a["fallback"]:
                assert a["text"] == b["text"] and a["sha256"] == b["sha256"]
        assert len(columns) == len(s["metrics"]) and all(len(c)==len(subset) for c in columns.values())
        for name,col in columns.items():
            for key,values in zip(UPSTREAM,zip(*col)):
                assert abs(100*mean(values)-s["metrics"][name][key]) < 1e-8
        for base,comparison in s["comparison"].items():
            paired = [(labels[tid,s["method"]],labels[tid,base]) for tid in subset]
            correct = sum(p for p,_ in paired)
            baseline = sum(b for _,b in paired)
            calculated = dict(n=len(subset),correct=correct,baseline_correct=baseline,
                              wins=sum(p>b for p,b in paired),losses=sum(p<b for p,b in paired),
                              gain_pp=round(100*(correct-baseline)/len(subset),4))
            for k in ("n","correct","baseline_correct","wins","losses","gain_pp"):
                assert calculated[k] == comparison[k]
        inspected[tag] = {"n":len(subset),"validated_metric_rows":len(labels)}
    return dict(model=saved["model"],phase=saved["phase"],predictions_sha256=digest(predictions),verified=inspected)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("predictions",type=Path)
    cli.add_argument("report",type=Path)
    cli.add_argument("--output",type=Path)
    a=cli.parse_args()
    result=verify(a.predictions,a.report)
    content=json.dumps(result,indent=2)
    if a.output:a.output.write_text(content+"\n",encoding="utf8")
    print(content)
