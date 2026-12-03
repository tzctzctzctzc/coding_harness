"""Verify the released Qwen shards before conversion or inference."""
import hashlib
import json
import sys
from pathlib import Path

def main(metadata,root):
    entries=json.loads(Path(metadata).read_text())["Data"]["Files"]
    for x in entries:
        name=x["Path"]
        if not name.endswith(".safetensors"):continue
        path=Path(root)/name
        if path.stat().st_size!=x["Size"]:raise ValueError(name)
        digest=hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda:f.read(8<<20),b""):digest.update(block)
        if digest.hexdigest()!=x["Sha256"]:raise ValueError("digest "+name)
        print("verified",name,flush=True)
if __name__=="__main__":main(*sys.argv[1:])

