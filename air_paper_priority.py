"""Complete the 21 shared fallback queries before spending GPU time on the older full-set ablations."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from air_chunks import ROOT
from air_resume_main import finish_remaining

R=ROOT/"results"
T=R/"air_method_trials"


def command(pid):
    return Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")


def check(path):
    data=path.read_bytes()
    if not data.endswith(b"\n"):raise EOFError(path)
    rows=[json.loads(s) for s in data.splitlines()]
    assert len(rows)==len({(x["arm"],x["id"]) for x in rows})
    assert all(x["execution"]=="upstream" and x["input_tokens"]==x["engine_input_tokens"]<=8000
               and 0<=x["generated_tokens"]<=48 for x in rows)
    return data,dict(rows=len(rows),arms=Counter(x["arm"] for x in rows),sha256=hashlib.sha256(data).hexdigest())


def handover(controller,driver,engine):
    marker=R/"air_generation_queue/selected.done"
    while not marker.is_file():
        if marker.with_suffix(".failed").exists() or not Path(f"/proc/{driver}").is_dir():
            raise RuntimeError("Selected generation stopped before completing all paired predictions")
        time.sleep(5)
    assert b"air_resume_main.py" in command(controller)
    assert b"air_study.py" in command(driver) and b"full" in command(driver)
    assert f"PPid:\t{controller}\n" in Path(f"/proc/{driver}/status").read_text()
    status=Path(f"/proc/{engine}/status").read_text()
    assert "EngineCor" in status and f"PPid:\t{driver}\n" in status
    subset={}
    for tag,expected in (("cceval",5288),("repoapi",4800)):
        _,subset[tag]=check(T/"full_upstream"/(tag+"_full.jsonl"))
        assert subset[tag]["rows"]==expected
    os.kill(controller,signal.SIGSTOP);os.kill(driver,signal.SIGSTOP)
    try:
        for attempt in range(6):
            try:
                records={t:check(R/"air_predictions"/(t+"_full.jsonl")) for t in subset}
                break
            except EOFError:
                if attempt==5:raise
                os.kill(driver,signal.SIGCONT);time.sleep(1);os.kill(driver,signal.SIGSTOP)
        folder=R/"air_before_final_controls";folder.mkdir(exist_ok=True)
        for t,(data,_) in records.items():
            (folder/(t+"_full.jsonl")).write_bytes(data)
        record=dict(selected=subset,previous={t:x[1] for t,x in records.items()})
        (folder/"snapshot.json").write_text(json.dumps(record,indent=2))
    except BaseException:
        os.kill(driver,signal.SIGCONT);os.kill(controller,signal.SIGCONT)
        raise
    for pid in (controller,driver):os.kill(pid,signal.SIGTERM)
    for pid in (controller,driver):
        try:os.kill(pid,signal.SIGCONT)
        except ProcessLookupError:pass
    if Path(f"/proc/{engine}").exists():os.kill(engine,signal.SIGTERM)
    for _ in range(60):
        if not Path(f"/proc/{engine}/cmdline").exists() or not Path(f"/proc/{engine}/cmdline").read_bytes():break
        time.sleep(1)
    print("Verified and retained every selected and previous full prediction",record,flush=True)


def generate():
    from air_chunks import use_chunk_parser
    use_chunk_parser()
    from generator import Generator
    from air_missing import main as missing
    from air_cursor_heal import promote
    from air_study import run
    os.environ["AIR_EXECUTION"]="upstream"
    gen=Generator(str(ROOT/"assets/Qwen2.5-Coder-7B"))
    assert gen.backend=="vllm"
    if not (R/"air_missing_fallback_predictions.jsonl").is_file():missing(gen.llm)
    subprocess.run([sys.executable,"-u","air_run_manifest.py"],check=True,cwd=ROOT,
                   env=dict(os.environ,CUDA_VISIBLE_DEVICES=""))
    arms=json.loads((R/"air_full_selection.json").read_text())
    frozen=json.loads((R/"air_frozen_methods.json").read_text())
    run("full",arms,shared={"engine":gen.llm,"texts":{},"lengths":{}},
        primary={tag:("air",m["primary"]) for tag,m in frozen.items()},between_batches=lambda engine:promote("paper",engine))
    while not promote("paper",gen.llm):time.sleep(15)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--handover",nargs=3,type=int);p.add_argument("--generate",action="store_true")
    args=p.parse_args()
    if args.generate:generate()
    else:
        if args.handover:handover(*args.handover)
        subprocess.run([sys.executable,"-u",__file__,"--generate"],cwd=ROOT,check=True)
        finish_remaining()
