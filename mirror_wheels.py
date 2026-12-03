import concurrent.futures as cf,os,sys,pathlib
import fastassets as fa
from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename
fa.block=1024*1024
pri={v:k for k,v in enumerate(sys_tags())}
specs="pyarrow:16.1.0 pandas:2.1.4 tokenizers:0.21.4 transformers:4.48.3 safetensors:0.5.3 regex:2024.11.6 huggingface-hub:0.28.1 tree-sitter:0.20.4 rapidfuzz:3.9.7 sympy:1.13.1 networkx:3.2.1 numpy:1.26.4".split()
def single(spec):
 n,v=spec.split(':');obj=fa.info(f'https://pypi.org/pypi/{n}/{v}/json'); opts=[]
 for f in obj['urls']:
  if f['filename'].endswith('.whl'):
   common=set(parse_wheel_filename(f['filename'])[3])&pri.keys()
   if common:opts.append((min(pri[t] for t in common),f['filename'],f))
 _,nm,f=min(opts);dst=pathlib.Path("wheels")/nm
 if dst.exists():return
 url=f["url"].replace("files.pythonhosted.org","pypi.tuna.tsinghua.edu.cn")
 p=pathlib.Path("tmp/mirror")/nm
 fa.download(url,p,f['size'],f['digests']['sha256']);os.replace(p,dst)
with cf.ThreadPoolExecutor(12) as ex:
 futures=[ex.submit(single,s) for s in specs]
 for f in cf.as_completed(futures):
  try:f.result()
  except Exception as e:print("failed",repr(e),flush=True)
