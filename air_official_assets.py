"""Pin RepoCoder source, the CodeGen tokenizer and the published 2k cursor inputs."""
import hashlib
import base64
import json
from pathlib import Path
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parent
ST=ROOT/".staging"
CODET="35f54d60b152cc31d134b788e702878ad613d9f7"
CODEGEN="62dfb58dbc7b5f04a3bc9b3ce0786fc82f1871b8"
FILES=("utils.py","make_window.py","build_prompt.py","search_code.py","build_vector.py","run_pipeline.py")
ASSETS=("tokenizer.json",)
def download(url,dest):
    if dest.exists() and dest.stat().st_size:return
    tmp=dest.with_suffix(".part")
    subprocess.run(["curl.exe","-fsSL","--retry","2","--connect-timeout","10","--max-time","90","-o",str(tmp),url],check=True)
    tmp.replace(dest)

def main():
    folder=ST/"repocoder_original"
    folder.mkdir(exist_ok=True)
    for group, names, url in [("upstream",FILES,f"https://raw.githubusercontent.com/microsoft/CodeT/{CODET}/RepoCoder/"),
                              ("codegen_tokenizer",ASSETS,f"https://huggingface.co/Salesforce/codegen-6B-mono/resolve/{CODEGEN}/")]:
        target=folder/group;target.mkdir(exist_ok=True)
        for name in names:
            dest=target/name
            if group=="upstream" and not dest.exists():
                metadata=ST/("repocoder_"+name+".json")
                download(f"https://api.github.com/repos/microsoft/CodeT/contents/RepoCoder/{name}?ref={CODET}",metadata)
                record=json.loads(metadata.read_bytes());data=base64.b64decode(record["content"])
                assert hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()==record["sha"]
                dest.write_bytes(data)
            elif group=="codegen_tokenizer":
                mirror=ST/"codegen_modelscope_raw.json"
                if not mirror.is_file():download("https://modelscope.cn/models/Salesforce/codegen-6b-mono/resolve/master/tokenizer.json",mirror)
                data=mirror.read_bytes();blob=hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
                assert blob=="e7c373e4b1189082ddcda33aaf2839bb1c04bb81",blob
                dest.write_bytes(data)
            else:download(url+name,dest)
    # The upstream one-gram vectorizer uses p50k_base independently of the generator.
    vocab=folder/"p50k_base.tiktoken"
    if not vocab.exists() or vocab.stat().st_size!=836186:
        temp=folder/"p50k_complete.tiktoken"
        download("https://openaipublic.blob.core.windows.net/encodings/p50k_base.tiktoken",temp)
        assert temp.stat().st_size==836186
        temp.replace(vocab)
    assert hashlib.sha256((folder/"p50k_base.tiktoken").read_bytes()).hexdigest()=="94b5ca7dff4d00767bc256fdd1b27e5b17361d7b8a5f968547f9f23eb70d2069"
    with zipfile.ZipFile(ST/"canonical_datasets.zip") as z:
        for size in ("1k","2k"):
            members=[n for n in z.namelist() if n.endswith(f"api_level_completion_{size}_context_codegen.test.jsonl") and "__MACOSX" not in n]
            assert len(members)==1
            with (folder/f"official_cursors_{size}.jsonl").open("w",encoding="utf8") as f:
                for value in z.open(members[0]):
                    r=json.loads(value);m=r["metadata"]
                    f.write(json.dumps(dict(id=m["task_id"],file=m["fpath_tuple"],line=m["line_no"],start=m["context_start_lineno"],left=r["prompt"]))+"\n")
    manifest={p.relative_to(folder).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.rglob("*") if p.is_file() and p.name!="hashes.json"}
    (folder/"hashes.json").write_text(json.dumps(dict(codet=CODET,codegen=CODEGEN,sha256=manifest),indent=2))
    bundle=ST/"repocoder_original.zip"
    with zipfile.ZipFile(bundle,"w",zipfile.ZIP_DEFLATED) as z:
        for p in folder.rglob("*"):
            if p.is_file():z.write(p,p.relative_to(folder).as_posix())
    print("verified assets",len(manifest),"archive bytes",bundle.stat().st_size)

if __name__=="__main__":main()
