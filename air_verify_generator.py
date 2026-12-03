"""Verify local generator weights and tokenizer against their published SHA-256 digests."""
import hashlib
import json
from pathlib import Path
import urllib.request
ROOT=Path(__file__).resolve().parent

def main():
    base=ROOT/"assets/Qwen2.5-Coder-7B"
    url="https://www.modelscope.cn/api/v1/models/Qwen/Qwen2.5-Coder-7B/repo/files?Revision=master&Recursive=true"
    with urllib.request.urlopen(url,timeout=40) as r:entries=json.load(r)["Data"]["Files"]
    files=[e for e in entries if "/" not in e["Path"] and (e["Path"].endswith(".safetensors") or e["Path"] in ("tokenizer.json","tokenizer_config.json","config.json","model.safetensors.index.json","merges.txt","vocab.json","generation_config.json"))]
    report=[]
    for e in files:
        p=base/e["Path"];h=hashlib.sha256()
        with p.open("rb") as f:
            for b in iter(lambda:f.read(8<<20),b""):h.update(b)
        digest=h.hexdigest()
        if digest!=e["Sha256"]:raise ValueError(("generator differs from release",p.name,digest,e["Sha256"]))
        report.append(dict(name=p.name,revision=e["Revision"],bytes=e["Size"],sha256=digest))
    assert len([r for r in report if r["name"].endswith(".safetensors")])==4
    (ROOT/"results/Qwen2.5-Coder-7B_air_files.json").write_text(json.dumps(report,indent=1))
    print("verified generator and tokenizer",len(report),sum(r["bytes"] for r in report))
if __name__=="__main__":main()
