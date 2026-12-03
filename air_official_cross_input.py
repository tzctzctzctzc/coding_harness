"""Export the published no-oracle UniXcoder retrieval inputs without reference completions."""
import gzip
import json
from pathlib import Path
import tarfile

def main():
    stage=Path(__file__).resolve().parent/".staging"
    output=stage/"official_cross_rg1_blind.jsonl.gz"
    count=0
    with tarfile.open(stage/"canonical_crosscodeeval_data.tar.xz","r|xz") as archive,gzip.open(output.with_suffix(".tmp"),"wt",encoding="utf8") as out:
        for member in archive:
            if member.name.strip("./")!="python/line_completion_rg1_unixcoder_cosine_sim.jsonl":continue
            for line in archive.extractfile(member):
                r=json.loads(line);m=r["metadata"]
                out.write(json.dumps(dict(id=m["task_id"],repo=m["repository"],file=m["file"],left=r["prompt"],retrieved=r["crossfile_context"]["text"]))+"\n")
                count+=1
            break
    assert count==2665,count
    output.with_suffix(".tmp").replace(output)
    print("CrossCodeEval published retrieval inputs",count,output.stat().st_size)
if __name__=="__main__":main()
