"""Record upstream revisions and hashes used by this evaluation."""
import hashlib
import json
import zipfile
from importlib.metadata import version
from prepare import ROOT,ASSETS,RESULTS
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda:f.read(4<<20),b""):h.update(part)
    return h.hexdigest()
def main():
    stage=ROOT/".staging"
    src=ASSETS/"qwen_files.json"
    seven={x["Path"]:x["Sha256"] for x in json.loads(src.read_text())["Data"]["Files"] if x["Path"].endswith(".safetensors")}
    repo=zipfile.ZipFile(stage/"RLCoder.zip").comment.decode()
    obj={"upstream_rlcoder_commit":repo,"upstream_rlcoder":"https://github.com/DeepSoftwareAnalytics/RLCoder/tree/"+repo,
         "gguf_backend":"llama.cpp b5046, F16, all layers on GPU","generation_gpu":"NVIDIA GeForce RTX 3090, 49152 MiB",
         "driver":"595.91.07","retrieval_gpu":"NVIDIA GeForce RTX 4060 Laptop GPU","retrieval_packages":{n:version(n) for n in ("torch","transformers","rank-bm25","pyarrow","tokenizers")},
         "sha256":{str(p.relative_to(ROOT)):sha(p) for p in [ASSETS/"RLRetriever"/"pytorch_model.bin",ASSETS/"Qwen2.5-Coder-1.5B"/"model.safetensors",ASSETS/"test.parquet",ASSETS/"test.jsonl",stage/"llama-b5046-src.tar.gz",RESULTS/"manifest.json",RESULTS/"frozen_comparison.json",RESULTS/"hold_prompts.jsonl.gz"]},
         "Qwen2.5-Coder-7B_source_sha256":seven}
    (RESULTS/"runtime_provenance.json").write_text(json.dumps(obj,indent=2))
    print("recorded upstream revisions and",len(obj["sha256"])+len(seven),"SHA-256 hashes")
if __name__=="__main__":main()

