"""Continuously relay only this run's ready prompt shards and finished predictions over SFTP."""
from concurrent.futures import ThreadPoolExecutor
import getpass
import json
from pathlib import Path
import sys
import time
import paramiko
from transfer import ROOT,REMOTE

def connect(host,port,password):
    client=paramiko.SSHClient()
    client.load_host_keys(str(ROOT.parent/".westd_known_hosts"))
    client.connect(host,port=port,username="root",password=password,allow_agent=False,look_for_keys=False,timeout=20)
    client.get_transport().set_keepalive(20)
    return client

def main(host,port):
    password=getpass.getpass("SSH password: ")
    done=set();uploaded=set();sizes={"cceval":42,"repoapi":25}
    while len(done)<sum(sizes.values()):
        client=None
        try:
            client=connect(host,port,password)
            print("connected",flush=True)
            with client.open_sftp() as ftp:
                while len(done)<sum(sizes.values()):
                    for tag,n in sizes.items():
                        folder=ROOT/"results"/("full_"+tag)
                        folder.mkdir(exist_ok=True)
                        remote=REMOTE+"full/"+tag+"/"
                        listing={obj.filename:obj for obj in ftp.listdir_attr(remote)}
                        up=down=0
                        for i in range(n):
                            fn=f"prompts_{i:03}.jsonl.gz"; sf=folder/fn; k=(tag,i)
                            if k not in uploaded and sf.is_file():
                                if fn not in listing or listing[fn].st_size!=sf.stat().st_size:
                                    ftp.put(str(sf),remote+fn+".relay");ftp.posix_rename(remote+fn+".relay",remote+fn);up+=1
                                uploaded.add(k)
                            pn=f"7B_pred_{i:03}.jsonl";dest=folder/pn
                            if k not in done and pn in listing:
                                if not dest.is_file() or dest.stat().st_size!=listing[pn].st_size:
                                    temp=dest.with_suffix(".partial");ftp.get(remote+pn,str(temp));temp.replace(dest);down+=1
                                done.add(k)
                        if up or down:print(tag,"uploaded",up,"downloaded",down,"total",len(done),flush=True)
                    time.sleep(3)
        except KeyboardInterrupt:raise
        except (OSError,EOFError,paramiko.SSHException) as e:
            print(type(e).__name__,str(e)[:150],flush=True);time.sleep(3)
        finally:
            if client is not None:client.close()
    print("ALL PREDICTIONS LOCAL",len(done),flush=True)
if __name__=="__main__":main(sys.argv[1],int(sys.argv[2]))

