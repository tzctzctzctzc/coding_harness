"""Measure whether published benchmark file bundles reproduce intact commit snapshots."""
import json
import hashlib
from collections import defaultdict
from pathlib import Path, PurePosixPath
import tarfile
import io
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parent
def canonical(text):
    return text.replace("\r\n","\n").replace("\r","\n").strip()

def main():
    root=ROOT/".staging/air-repositories"
    refs={r["metadata"]["task_id"]:r for r in map(json.loads,(ROOT/"assets/test.jsonl").read_text(encoding="utf8").splitlines())}
    sources=defaultdict(dict)
    conflicts=defaultdict(set)
    for batch in pq.ParquetFile(ROOT/"assets/test.parquet").iter_batches(batch_size=8):
        for row in batch.to_pylist():
            repo=refs[row["task_id"]]["metadata"]["repository"]
            # All bytes here come from the dataset's repository sources, not completion predictions.
            # Only cross-file entries are used. Never reconstruct a file by concatenating any label.
            for obj in row["crossfile_context"]:
                name=obj["path"].replace("\\","/").lstrip("/")
                if PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts:raise ValueError(name)
                text=obj["text"]
                if name in sources[repo] and canonical(text)!=canonical(sources[repo][name]):conflicts[repo].add(name)
                sources[repo][name]=text
    result={}
    with tarfile.open(ROOT/".staging/air_exported_sources.tar.gz","w:gz",compresslevel=2) as ar:
        for repo,files in sources.items():
            folder=root/repo
            a={p.relative_to(folder).as_posix():p for p in folder.rglob("*.py")} if (folder/".source.json").exists() else {}
            matches=sum(canonical(a[n].read_bytes().decode("utf8",errors="replace"))==canonical(files[n]) for n in a.keys()&files.keys())
            result[repo]={"official_files":len(a),"export_files":len(files),"common":len(a.keys()&files.keys()),"same_text":matches,"conflicts":sorted(conflicts[repo])}
            if not a:
                for n,content in sorted(files.items()):
                    buf=content.encode("utf8")
                    header=tarfile.TarInfo(f"{repo}/{n}");header.size=len(buf)
                    ar.addfile(header,io.BytesIO(buf))
    (ROOT/"results/air_source_coverage.json").write_text(json.dumps(result,indent=1))
    valid=[d for d in result.values() if d["official_files"]]
    print(len(valid),sum(d["official_files"]==d["export_files"]==d["same_text"] for d in valid),
          "files by source, intersection, byte-normalized equality",
          [sum(d[k] for d in valid) for k in ("official_files","export_files","common","same_text")],
          "conflicting repositories",sum(bool(x["conflicts"]) for x in result.values()))
if __name__=="__main__":main()
