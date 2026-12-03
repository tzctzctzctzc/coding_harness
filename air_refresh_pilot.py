"""Continue a completed pilot from its flushed records using the expanded, prepacked arm list."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from air_chunks import ROOT
R=ROOT/"results";O=R/"air_official_protocol"
def main(pid,engine):
    while not (O/"pilot_scores.json").is_file():
        if not Path(f"/proc/{pid}").exists():raise RuntimeError("pilot terminated before its scores")
        time.sleep(3)
    expected={tag:n for tag,n in (("cceval",256),("repoapi",512))}
    saved={}
    for tag,n in expected.items():
        path=O/(tag+"_predictions.jsonl");data=path.read_bytes();rows=[json.loads(x) for x in data.splitlines()]
        keys={(r["id"],r["arm"]) for r in rows}
        assert len(rows)==len(keys)==n and data.endswith(b"\n")
        saved[tag]=dict(n=n,sha256=hashlib.sha256(data).hexdigest())
    assert (R/"air_two_benchmark_pilot_v2.gz").is_file()
    cmd=Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    assert b"air_trial_runner.py" in cmd and b"dev" in cmd and b"--with-official" in cmd
    stat=Path(f"/proc/{engine}/status").read_text()
    assert f"PPid:\t{pid}\n" in stat and "EngineCor" in stat
    (R/"air_official_pilot_checkpoint.json").write_text(json.dumps(saved,indent=2))
    os.kill(pid,signal.SIGTERM)
    if Path(f"/proc/{engine}").exists():os.kill(engine,signal.SIGTERM)
    for _ in range(45):
        if not Path(f"/proc/{engine}").exists():break
        time.sleep(1)
    subprocess.run([sys.executable,"-u","air_trial_runner.py","dev","--with-official"],check=True,cwd=ROOT)
if __name__=="__main__":main(int(sys.argv[1]),int(sys.argv[2]))
