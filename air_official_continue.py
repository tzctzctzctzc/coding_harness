"""Finish the official-protocol development, frozen full runs and matched AIRCoder control."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from air_chunks import ROOT

R = ROOT / "results"
O = R / "air_official_protocol"
D = O / "air_rival"
T = R / "air_method_trials"


def args_for(pid):
    return Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")


def children(pid):
    path = Path(f"/proc/{pid}/task/{pid}/children")
    return [int(n) for n in path.read_text().split()]


def saved_predictions():
    snapshot = {}
    for tag in ("cceval", "repoapi"):
        raw = (O / (tag + "_predictions.jsonl")).read_bytes()
        rows = [json.loads(x) for x in raw.splitlines()]
        assert raw.endswith(b"\n") and len({(r["id"], r["arm"]) for r in rows}) == len(rows)
        snapshot[tag] = {"rows": len(rows), "sha256": hashlib.sha256(raw).hexdigest()}
    return snapshot


def handover(wrapper, waiter):
    import air_official_eval as official
    assert official.pack_ready()
    while not (T / "selection.json").exists():
        if not Path(f"/proc/{wrapper}").exists():
            raise RuntimeError("The prior development worker exited before freezing its selection.")
        time.sleep(4)
    assert b"air_refresh_pilot.py" in args_for(wrapper)
    assert all(v in args_for(waiter) for v in (b"air_official_rival.py", b"supervise", str(wrapper).encode()))
    assert not children(waiter)
    driver, = children(wrapper)
    assert all(v in args_for(driver) for v in (b"air_trial_runner.py", b"dev", b"--with-official"))
    engine, = [p for p in children(driver) if "EngineCor" in Path(f"/proc/{p}/comm").read_text()]
    os.kill(driver, signal.SIGSTOP)
    try:
        snapshot = saved_predictions()
        (O / "expanded_checkpoint.json").write_text(json.dumps(snapshot, indent=2))
    except BaseException:
        os.kill(driver, signal.SIGCONT)
        raise
    os.kill(waiter, signal.SIGTERM)
    os.kill(driver, signal.SIGTERM)
    os.kill(driver, signal.SIGCONT)
    if Path(f"/proc/{engine}").exists():
        os.kill(engine, signal.SIGTERM)
    for _ in range(60):
        if not Path(f"/proc/{engine}/cmdline").exists() or not Path(f"/proc/{engine}/cmdline").read_bytes():
            break
        time.sleep(1)
    print("Retained previous official predictions", snapshot, flush=True)


def prioritize_matched_dev(driver):
    import air_official_rival as rival
    assert (O / "dev_scores.json").is_file() and (O / "selection.json").is_file()
    rival.audit_inputs()
    assert len({r["id"] for r in rival.read(D / "df.jsonl")}) == 1600
    assert all(v in args_for(driver) for v in (b"air_official_continue.py", b"--handover"))
    engine, = [p for p in children(driver) if "EngineCor" in Path(f"/proc/{p}/comm").read_text()]
    os.kill(driver, signal.SIGSTOP)
    try:
        snapshot = saved_predictions()
        assert snapshot["cceval"]["rows"] >= 1024 and snapshot["repoapi"]["rows"] >= 2560
        (O / "frozen_checkpoint.json").write_text(json.dumps(snapshot, indent=2))
    except BaseException:
        os.kill(driver, signal.SIGCONT)
        raise
    os.kill(driver, signal.SIGTERM)
    os.kill(driver, signal.SIGCONT)
    if Path(f"/proc/{engine}").exists():
        os.kill(engine, signal.SIGTERM)
    for _ in range(60):
        if not Path(f"/proc/{engine}/cmdline").exists() or not Path(f"/proc/{engine}/cmdline").read_bytes():
            break
        time.sleep(1)
    print("Validated frozen official arms, retained outputs", snapshot, flush=True)


def finish_frozen():
    import air_official_eval as official
    import air_official_rival as rival
    engine = rival.generate(phase="dev")
    rival.compare("dev")
    shared = official.generate("full", {"engine": engine})
    official.score("full")
    rival.generate(shared["engine"])
    rival.compare()
    print("Verified frozen methods against AIRCoder on development and full sets", flush=True)


def main():
    import air_official_eval as official
    import air_official_rival as rival
    env = dict(os.environ, AIR_DEP_FRACTION=".39", AIR_DEP_SEQS="20")
    with (D / "dependency_generation.log").open("a") as log:
        subprocess.run([sys.executable, "-u", "air_dependencies.py", str(D / "blind.jsonl"), str(D / "df.jsonl")],
                       env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    rank = None
    if not (D / "repoapi_inputs.jsonl.gz").is_file():
        with (D / "ranking.log").open("a") as log:
            rank = subprocess.Popen([sys.executable, "-u", "air_official_rival.py", "repo"],
                                    cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    shared = None
    for phase in ("pilot", "dev", "full"):
        shared = official.generate(phase, shared)
        official.score(phase)
    if rank is not None and rank.wait():
        raise RuntimeError("Check air_rival/ranking.log before resuming.")
    rival.generate(shared["engine"])
    rival.compare()
    print("Verified both official full-set comparisons", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--handover", type=int, nargs=2)
    mode.add_argument("--prioritize-matched-dev", type=int)
    mode.add_argument("--resume-frozen", action="store_true")
    option = p.parse_args()
    if option.prioritize_matched_dev or option.resume_frozen:
        if option.prioritize_matched_dev:
            prioritize_matched_dev(option.prioritize_matched_dev)
        finish_frozen()
    else:
        if option.handover:
            handover(*option.handover)
        main()
