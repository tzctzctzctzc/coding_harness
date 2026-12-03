"""Check full ID and answer parity against the two original benchmark publishers."""
import hashlib
import json
import subprocess
import tarfile
import zipfile
from pathlib import Path
from stage_deps import OUT,meta
from prepare import ASSETS,RESULTS,load_jsonl

def fetch(repo,path):
    data=meta("https://api.github.com/repos/"+repo+"/contents/"+path)
    local=OUT/("canonical_"+Path(path).name)
    if not local.exists() or local.stat().st_size!=data["size"]:
        subprocess.run(["curl.exe","-fsSL","--retry","3","--max-time","240",data["download_url"],"-o",str(local)],check=True)
    raw=local.read_bytes()
    if hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=data["sha"]:raise ValueError(repo+" blob checksum")
    return local,data["sha"]

def parity(official,release,source_sha,member):
    def table(rows):
        return {r["metadata"]["task_id"]:r.get("groundtruth",r["metadata"].get("ground_truth")) for r in rows}
    a,b=table(official),table(release)
    if len(a)!=len(official) or len(b)!=len(release):raise ValueError("duplicate task IDs")
    shared=a.keys()&b.keys()
    return {"original_items":len(a),"rlcoder_items":len(b),"shared_ids":len(shared),
            "exact_answer_equal":sum(a[i]==b[i] for i in shared),"stripped_answer_equal":sum(a[i].strip()==b[i].strip() for i in shared),
            "original_git_blob_sha1":source_sha,"archive_member":member}

def main():
    cc,ccsha=fetch("amazon-science/cceval","data/crosscodeeval_data.tar.xz")
    with tarfile.open(cc) as t:
        files=[x for x in t.getmembers() if x.name.split("/")[-2:]==["python","line_completion.jsonl"]]
        if len(files)!=1:raise ValueError([x.name for x in t.getmembers() if "/python/" in x.name][:12])
        ccinfo=parity([json.loads(l) for l in t.extractfile(files[0])],load_jsonl(ASSETS/"test.jsonl"),ccsha,files[0].name)
    re,resha=fetch("microsoft/CodeT","RepoCoder/datasets/datasets.zip")
    with zipfile.ZipFile(re) as z:
        choices=[n for n in z.namelist() if n.endswith("api_level_completion_2k_context_codegen.test.jsonl") and "__MACOSX" not in n]
        if len(choices)!=1:raise ValueError(choices)
        with z.open(choices[0]) as f:repo=parity([json.loads(l) for l in f],load_jsonl(ASSETS/"repoeval_api"/"test.jsonl"),resha,choices[0])
    res={"cceval":ccinfo,"repoapi":repo}
    (RESULTS/"canonical_benchmark_parity.json").write_text(json.dumps(res,indent=2))
    print(json.dumps(res),flush=True)
if __name__=="__main__":main()

