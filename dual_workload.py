"""Measure useful production outputs while alternately giving each resident model sole access to the GPU."""
import json
import os
import signal
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
D=ROOT/"results"

def pid_for(port):
    for p in Path("/proc").iterdir():
        if not p.name.isnumeric():continue
        try:
            argv=(p/"cmdline").read_bytes().decode().split("\x00")
            if not argv or not argv[0].endswith("llama-server") or (p/"cwd").resolve()!=ROOT:continue
            if "--port" in argv and argv[argv.index("--port")+1]==str(port):return int(p.name)
        except (OSError,ValueError,IndexError):
            pass
    raise RuntimeError(f"experiment server {port} not found")

def files():
    return [*D.glob("pc_*.jsonl"),*(D/"qwen32_q4km").glob("pc_*.jsonl")]

def measure(label,seconds=45):
    time.sleep(3)
    offsets={p:p.stat().st_size for p in files()}
    start=time.monotonic();time.sleep(seconds)
    tally={"7b":[0,0,0],"32b":[0,0,0]}
    for p in files():
        bucket=tally["7b" if p.parent==D else "32b"]
        with p.open("rb") as f:
            f.seek(offsets.get(p,0))
            for line in f:
                try:r=json.loads(line)
                except ValueError:continue
                bucket[0]+=1;bucket[1]+=r["n"];bucket[2]+=int(r["key"].startswith("repoapi-"))
    row=dict(layout=label,seconds=time.monotonic()-start,results_items_tokens_repoitems=tally)
    print(row,flush=True)
    return row


def main():
    p7,p32=pid_for(18430),pid_for(18433)
    output=[]
    try:
        output.append(measure("both_before"))
        os.kill(p32,signal.SIGSTOP)
        output.append(measure("7b_only"))
        os.kill(p32,signal.SIGCONT)
        os.kill(p7,signal.SIGSTOP)
        output.append(measure("32b_only"))
        os.kill(p7,signal.SIGCONT)
        output.append(measure("both_after"))
    finally:
        for pid in (p7,p32):
            try:os.kill(pid,signal.SIGCONT)
            except ProcessLookupError:pass
    (D/"mixed_production_throughput.json").write_text(json.dumps(output,indent=2))


if __name__=="__main__":
    main()

