"""Run blind dependency extraction between development batches so independent retrieval can overlap."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
def call(label,*args):
    path=ROOT/"results"/("air_"+label+".log")
    with path.open("a") as f:
        print("start",time.ctime(),label,flush=True)
        subprocess.run([sys.executable,"-u",*args],stdout=f,stderr=subprocess.STDOUT,check=True,cwd=ROOT)
    print("end",time.ctime(),label,flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("parent",type=int);args=parser.parse_args()
    while Path(f"/proc/{args.parent}").exists():time.sleep(10)
    call("df_confirm","air_dependencies.py","air_confirm_blind.jsonl","results/air_df_confirm.jsonl")
    call("supplement_pilot","air_study.py","dev","results/air_supplement_selection.json","--first","128")
    for tag in ("repoapi","cceval"):
        call("df_"+tag,"air_dependencies.py",f"air_all_{tag}_blind.jsonl",f"results/air_df_{tag}.jsonl")
if __name__=="__main__":main()
