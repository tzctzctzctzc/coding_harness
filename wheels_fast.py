from fastassets import download,info
from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
tags=list(sys_tags()); pri={t:i for i,t in enumerate(tags)}
specs="transformers:4.48.3 tokenizers:0.21.4 huggingface-hub:0.28.1 safetensors:0.5.3 regex:2024.11.6 filelock:3.16.1 fsspec:2024.12.0 packaging:24.2 tqdm:4.67.1 typing_extensions:4.12.2 pyarrow:16.1.0 pandas:2.1.4 rank-bm25:0.2.2 rapidfuzz:3.9.7 numpy:1.26.4 sympy:1.13.1 mpmath:1.3.0 networkx:3.2.1 tzdata:2025.1 tree-sitter:0.20.4 fuzzywuzzy:0.18.0 nltk:3.9.1 sacrebleu:2.4.3 joblib:1.4.2 lxml:5.3.0 portalocker:2.10.1 tabulate:0.9.0 colorama:0.4.6 click:8.1.8".split()
def wheel(spec):
 n,v=spec.split(":"); obj=info(f"https://pypi.org/pypi/{n}/{v}/json")
 options=[]
 for x in obj["urls"]:
  if not x["filename"].endswith(".whl"):continue
  valid=set(parse_wheel_filename(x["filename"])[3]).intersection(pri)
  if valid:options.append((min(pri[t] for t in valid),x["filename"],x))
 _,name,x=min(options)
 download(x["url"],"wheels/"+name,x["size"],x["digests"]["sha256"])
def bundle():
 url="https://download.pytorch.org/whl/cu118/torch-2.0.1%2Bcu118-cp310-cp310-linux_x86_64.whl"
 download(url,"wheels/torch-2.0.1+cu118-cp310-cp310-linux_x86_64.whl",2267321259)
with ThreadPoolExecutor(13) as p:
 fs=[p.submit(wheel,s) for s in specs]+[p.submit(bundle)]
 for f in as_completed(fs):
  try:f.result()
  except Exception as e:print("failed",repr(e),flush=True)
