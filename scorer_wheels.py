"""Stage the released scorer's Windows dependencies with PyPI SHA-256 checks."""
from pathlib import Path
import hashlib
import subprocess
from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename
from stage_deps import OUT,meta

def main():
    target=OUT/"scorer_wheels";target.mkdir(exist_ok=True)
    tags={t:i for i,t in enumerate(sys_tags())}
    specs={"tree-sitter":"0.20.4","tree-sitter-languages":"1.10.2","fuzzywuzzy":"0.18.0","Levenshtein":"0.25.1","rapidfuzz":"3.9.7","sacrebleu":"2.5.1","timeout-decorator":"0.5.0","portalocker":"2.10.1","colorama":"0.4.6","tabulate":"0.9.0"}
    for name,version in specs.items():
        options=[]
        for entry in meta(f"https://pypi.org/pypi/{name}/{version}/json")["urls"]:
            if entry["filename"].endswith(".whl"):
                matched=set(parse_wheel_filename(entry["filename"])[3])&tags.keys()
                if matched:options.append((min(tags[t] for t in matched),entry["filename"],entry))
            elif entry["packagetype"]=="sdist":options.append((20000,entry["filename"],entry))
        _,filename,e=min(options);f=target/filename
        if not f.exists():subprocess.run(["curl.exe","-fsSL","--retry","3","--max-time","120",e["url"],"-o",str(f)],check=True)
        if hashlib.sha256(f.read_bytes()).hexdigest()!=e["digests"]["sha256"]:raise RuntimeError(filename)
        print(filename,flush=True)
if __name__=="__main__":main()

