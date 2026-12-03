"""Verify that auxiliary retrieval uses the same released Python sources as the baseline."""
from collections import Counter
import hashlib
import json
import zipfile
from air_chunks import ROOT,CACHE,dataset
from air_witness import source
def main():
    out={};repos={tag:{r["metadata"]["repository"] for r in dataset(tag) if (CACHE/(r["metadata"]["repository"]+".pkl.gz")).exists()} for tag in ("cceval","repoapi")}
    invalid=[]
    for tag in repos:
        counts=Counter();diff=[]
        for repo in sorted(repos[tag]):
            folder=ROOT/"air_source/air-repositories"/repo
            if tag=="repoapi":
                with zipfile.ZipFile(ROOT/"air_repoeval.zip") as z:
                    pairs=[(n[len(repo)+1:],z.read(n)) for n in z.namelist() if n.startswith(repo+"/") and n.endswith(".py")]
            else:
                pairs=[(f.relative_to(folder).as_posix(),f.read_bytes()) for f in folder.rglob("*.py") if f.is_file() and not f.is_symlink()]
            canonical={}
            for path,raw in pairs:
                if path.rsplit("/",1)[-1]=="config_batch_dict.py":continue
                try:src=raw.decode("utf8").replace("\r\n","\n").replace("\r","\n")
                except UnicodeDecodeError:invalid.append((repo,path));continue
                canonical[path]=src
            provided={f["path"]:f["text"].replace("\r","\n") for f in source(repo,tag)}
            if canonical!=provided:diff.append([repo,sorted(set(canonical)^set(provided)),[k for k in canonical.keys()&provided.keys() if canonical[k]!=provided[k]]])
            counts["repos"]+=1;counts["files"]+=len(canonical)
        out[tag]=dict(counts=counts,differences=diff)
    out["invalid_files"]=invalid
    (ROOT/"results/air_source_parity.json").write_text(json.dumps(out,indent=2))
    print({k:(v["counts"],len(v["differences"])) for k,v in out.items() if isinstance(v,dict)},len(invalid))
if __name__=="__main__":main()
