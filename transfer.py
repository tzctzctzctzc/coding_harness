"""Transfer this experiment's artifacts using the SSH key recorded at first login."""
import concurrent.futures
import getpass
import json
import logging
from pathlib import Path
import sys
import threading
import time
import paramiko

ROOT = Path(__file__).resolve().parent
REMOTE = "/root/autodl-tmp/rlcoder_exp/"

def relative(name):
    parts=Path(name).parts
    if not parts or Path(name).is_absolute() or ".." in parts:
        raise ValueError("relative experiment path required")
    return Path(name).as_posix()

def main():
    host,port=sys.argv[1],int(sys.argv[2])
    client=paramiko.SSHClient()
    client.load_host_keys(str(ROOT.parent/".westd_known_hosts"))
    client.connect(host,port=port,username="root",password=getpass.getpass("SSH password: "),allow_agent=False,look_for_keys=False,timeout=18)
    client.get_transport().set_keepalive(25)
    print("READY",flush=True)
    def run(entry):
        op=entry["op"]
        name=relative(entry["remote"])
        remote=REMOTE+name
        local=Path(entry.get("local",ROOT/name)).resolve()
        with client.open_sftp() as ftp:
            if op=="put":
                try:
                    if ftp.stat(remote).st_size==local.stat().st_size:
                        print("already present",name,flush=True);return
                except FileNotFoundError:pass
                tmp=remote+".relay"
                start=time.monotonic()
                ftp.put(str(local),tmp,confirm=True)
                ftp.posix_rename(tmp,remote)
                print("uploaded",name,local.stat().st_size,round(time.monotonic()-start,1),flush=True)
            elif op=="get":
                local.parent.mkdir(parents=True,exist_ok=True)
                ftp.get(remote,str(local)+".partial")
                Path(str(local)+".partial").replace(local)
                print("downloaded",name,local.stat().st_size,flush=True)
            else:raise ValueError(op)
    def report(job):
        if job.exception():print("FAILED",repr(job.exception()),flush=True)
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        for line in sys.stdin:
            try:
                obj=json.loads(line)
                if obj.get("op")=="exit":break
                for item in obj.get("items",[obj]):pool.submit(run,item).add_done_callback(report)
            except Exception as e:print("FAILED",repr(e),flush=True)
    client.close()

if __name__=="__main__":main()
