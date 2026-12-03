"""Resume committed outputs, giving the published comparisons priority over ablations."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from air_chunks import ROOT
from air_next_stage import call
R=ROOT/"results";T=R/"air_method_trials"
def process(pid):
    path=Path(f"/proc/{pid}")
    return path.joinpath("cmdline").read_bytes().split(b"\0"),path.joinpath("status").read_text()
def checkpoint(pids):
    projection=(("air_trial_runner.py","full"),("air_line_ablation.py","--after-pid"),("air_finish.py",),("air_followthrough.py",),("air_study.py","full"))
    workers=pids[:-1];engine=pids[-1]
    for pid,expected in zip(workers,projection):
        cmd,_=process(pid)
        assert all(s.encode() in cmd for s in expected),(pid,cmd)
    _,status=process(engine);assert "EngineCor" in status and f"PPid:\t{workers[-1]}\n" in status
    frozen=read(R/"air_frozen_methods.json")
    folder=R/("air_checkpoint_"+str(int(time.time())));folder.mkdir()
    stopped=[]
    try:
        for pid in workers:
            os.kill(pid,signal.SIGSTOP);stopped.append(pid)
        time.sleep(.5)
        manifest={}
        for tag in frozen:
            path=R/"air_predictions"/(tag+"_full.jsonl");data=path.read_bytes()
            assert data.endswith(b"\n")
            rows=[json.loads(x) for x in data.splitlines()]
            assert rows and all(x["execution"]=="upstream" and x["generated_tokens"]<=48 for x in rows)
            assert len({(x["id"],x["arm"]) for x in rows})==len(rows)
            (folder/path.name).write_bytes(data)
            manifest[tag]=dict(n=len(rows),sha256=hashlib.sha256(data).hexdigest(),counts=Counter(x["arm"] for x in rows))
        assert sum(v["n"] for v in manifest.values())>=7442
        (folder/"snapshot.json").write_text(json.dumps(manifest,indent=2))
        print("saved and validated",folder,manifest,flush=True)
    except BaseException:
        for pid in stopped:os.kill(pid,signal.SIGCONT)
        raise
    for pid in workers:os.kill(pid,signal.SIGTERM)
    for pid in workers:
        try:os.kill(pid,signal.SIGCONT)
        except ProcessLookupError:pass
    if Path(f"/proc/{engine}").exists():os.kill(engine,signal.SIGTERM)
    time.sleep(5)
    assert not any(Path(f"/proc/{i}/cmdline").is_file() and Path(f"/proc/{i}/cmdline").read_bytes() for i in workers)
def read(path):return json.loads(path.read_text())
def submit_trial(queue):
    if not (T/"selection.json").is_file():return False
    selected=read(T/"selection.json")
    arms={t:list(dict.fromkeys(["air",*v])) for t,v in selected["arms"].items()}
    record={"selection":arms,"split":"full","output_dir":"results/air_method_trials/full_upstream"}
    tmp=queue/"selected.tmp";tmp.write_text(json.dumps(record));tmp.replace(queue/"selected.json")
    print("queued full development winners",selected["choices"],flush=True)
    return True
def main(pids):
    if pids:checkpoint(pids)
    queue=R/"air_generation_queue";queue.mkdir(exist_ok=True)
    os.environ.update(AIR_EXECUTION="upstream",AIR_JOB_QUEUE=str(queue))
    logfile=R/"air_frozen_generation_priority.log"
    with logfile.open("a") as f:
        worker=subprocess.Popen([sys.executable,"-u","air_study.py","full","results/air_full_selection.json"],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        submitted=any(queue.glob("selected.*"))
        while worker.poll() is None:
            if not submitted:submitted=submit_trial(queue)
            time.sleep(8)
        if worker.returncode:raise RuntimeError(("frozen generation failed",worker.returncode))
    finish_remaining()

def finish_remaining():
    os.environ["AIR_EXECUTION"]="upstream"
    from air_followthrough import score_split
    score_split("full",read(R/"air_full_selection.json"),read(R/"air_frozen_methods.json"))
    if not (R/"air_missing_fallback_predictions.jsonl").exists():call("missing_fallback","air_missing.py")
    # Only the selected prompts need GPU time here. The shared engine may already have produced all of them.
    while not (T/"selection.json").is_file():time.sleep(10)
    os.environ["PYTHONPATH"]="/root/air-protocol/benchmark:/root/air-protocol/ast"
    call("resume_selected_full","air_trial_runner.py","full")
    if not (R/"air_line_ablation_dev.json").is_file():call("line_ablation_dev","air_line_ablation.py")
    from air_finish import finish
    finish(os.getpid())
    print("finished full runs and controls",flush=True)
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--replace-pids",type=int,nargs=6)
    main(parser.parse_args().replace_pids)
