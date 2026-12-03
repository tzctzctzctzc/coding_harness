"""Recompute saved publisher labels on CPU and validate every stored completion against its reference."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import air_benchmark_score as metric


def check_batch(rows):
    metric.initialize()
    timings={"calls":0,"max_seconds":0.0}
    if os.name=="nt":
        # Windows has no SIGALRM. The same publisher parser runs here, recording whether any parse reaches its Linux five-second limit.
        import eval_utils
        parse=eval_utils.get_ast.__wrapped__
        def checked_parse(*args):
            start=time.perf_counter()
            result=parse(*args)
            elapsed=time.perf_counter()-start
            timings["calls"]+=1
            timings["max_seconds"]=max(timings["max_seconds"],elapsed)
            return result
        eval_utils.get_ast=checked_parse
    for row in rows:
        em=int(metric.evaluate((row["tag"],row["id"],row["text"])))
        assert em==row["em"],(row["tag"],row["arm"],row["id"],em,row["em"])
    assert timings["max_seconds"]<5
    return timings


def windows_batch(rows):
    # Separate short-lived parsers avoid native access violations during large Windows runs.
    run=subprocess.run([sys.executable,"-X","utf8",__file__,"--worker"],
                       input="".join(json.dumps(r)+"\n" for r in rows),capture_output=True,encoding="utf8")
    if run.returncode:
        raise RuntimeError((rows[0]["tag"],rows[0]["arm"],rows[0]["id"],len(rows),run.returncode,run.stderr[-1000:]))
    return json.loads(run.stdout.splitlines()[-1])


def verify(path,comparison=None,panels=None):
    seen=set();correct=Counter();counts=Counter();paired=defaultdict(list);groups=defaultdict(list)
    with path.open(encoding="utf8") as f:
        for row in map(json.loads,f):
            key=(row["tag"],row["arm"],row["id"])
            assert key not in seen
            seen.add(key)
            arm=row["tag"]+"/"+row["arm"]
            correct[arm]+=row["em"];counts[arm]+=1;groups[arm].append(row)
            if comparison is not None:
                paired.setdefault(row["tag"],[]).append(row)
    assert seen
    if os.name=="nt":
        batches=[rows[j:j+384] for rows in groups.values() for j in range(0,len(rows),384)]
        with ThreadPoolExecutor(max_workers=2) as pool:times=list(pool.map(windows_batch,batches))
        timings={"calls":sum(v["calls"] for v in times),"max_seconds":max(v["max_seconds"] for v in times)}
    else:
        timings=check_batch([row for rows in groups.values() for row in rows])
    if os.name=="nt" and any(k[0]=="cceval" for k in seen):
        assert timings["calls"]>0
    result={"rows":len(seen),"identical_labels":len(seen),"correct":dict(correct),"denominators":dict(counts),
            "platform":os.name,"observed_parser_times":timings}
    if comparison is not None:
        from air_dual_summary import pair
        result["paired"]={}
        for tag,official in comparison.items():
            rows=paired[tag];ids={r["id"] for r in rows};dev=set(panels[tag]["dev"]);confirm=set(panels[tag]["confirm"])
            label="ours/"+official["method"]
            assert len(ids)==official["full_n"] and not dev&confirm and dev|confirm<=ids
            subsets={"full":ids,"development":dev,"confirmation":confirm,"outside_panels":ids-dev-confirm}
            dev_repos={r["repo"] for r in rows if r["id"] in dev}
            subsets["outside_development_repos"]={r["id"] for r in rows if r["repo"] not in dev_repos}
            scores={control:{key:pair(rows,label,control,"em",members) for key,members in subsets.items()}
                    for control in sorted({r["arm"] for r in rows}-{label})}
            for control,sub in scores.items():
                row=sub["full"];common=control=="air_2k/repo_call"
                assert (row["correct"],row["baseline_correct"])==(official["ours"],official["air_with_same_call_extractor" if common else "air_2k"])
                assert (row["wins"],row["losses"])==(official["same_extractor_wins" if common else "wins"],official["same_extractor_losses" if common else "losses"])
            result["paired"][tag]=scores
    print("CPU labels verified",len(seen),dict(correct),flush=True)
    return result


if __name__=="__main__":
    if sys.argv[1:]==["--worker"]:
        print(json.dumps(check_batch([json.loads(line) for line in sys.stdin])),flush=True)
        sys.exit(0)
    p=argparse.ArgumentParser()
    p.add_argument("labels",type=Path)
    p.add_argument("--result",type=Path)
    p.add_argument("--comparison",type=Path)
    p.add_argument("--panels",type=Path)
    a=p.parse_args()
    if bool(a.comparison)!=bool(a.panels):p.error("supply both --comparison and --panels")
    result=verify(a.labels,json.loads(a.comparison.read_text()) if a.comparison else None,
                  json.loads(a.panels.read_text()) if a.panels else None)
    if a.result:a.result.write_text(json.dumps(result,indent=2),encoding="utf8")
