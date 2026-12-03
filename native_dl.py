import os,time,concurrent.futures as cf,threading,pathlib,hashlib,requests,random,sys
from urllib.parse import urlsplit
from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename
from fastassets import info
lock=threading.Lock()
def pull(links,dest,size,sha,workers=12):
 dest=pathlib.Path(dest)
 if dest.is_file():return
 dest.parent.mkdir(parents=True,exist_ok=True)
 tmp=dest.parent/(dest.name+".native");fd=os.open(tmp,os.O_CREAT|os.O_RDWR,0o644);os.ftruncate(fd,size)
 block=1048576 if size<300000000 else 2097152
 done=[0]
 def part(i):
  start=i*block;end=min(start+block,size)-1;pos=start
  order=[links[(i+k)%len(links)] for k in range(len(links))]
  for a in range(30):
   if pos>end:return
   url=order[a%len(order)];timer=time.monotonic()
   try:
    with requests.get(url,headers={'Range':f'bytes={pos}-{end}','Accept-Encoding':'identity'},timeout=(6,8),stream=True) as r:
     if r.status_code!=206 and not (r.status_code==200 and pos==0 and end==size-1):raise ValueError(r.status_code)
     if r.status_code==206 and not r.headers.get('Content-Range','').startswith(f'bytes {pos}-{end}/'):raise ValueError(r.headers.get('Content-Range'))
     for ch in r.iter_content(65536):
      os.pwrite(fd,ch,pos);pos+=len(ch)
      if pos<=end and time.monotonic()-timer>16:break
    if pos>end:
     with lock:
      done[0]+=1
      if done[0]%100==0:print(dest.name,done[0],flush=True)
     return
   except Exception:pass
  raise RuntimeError(f'part {i} ended at {pos}')
 with cf.ThreadPoolExecutor(workers) as e:
  list(e.map(part,range((size+block-1)//block)))
 os.close(fd)
 h=hashlib.sha256()
 with tmp.open('rb') as f:
  for buf in iter(lambda:f.read(8388608),b''):h.update(buf)
 if sha and h.hexdigest()!=sha:raise ValueError("checksum "+str(dest))
 os.replace(tmp,dest);print("DONE",dest,size,flush=True)
def packages():
 specs="pyarrow:16.1.0 pandas:2.1.4 tokenizers:0.21.4 transformers:4.48.3 safetensors:0.5.3 regex:2024.11.6 huggingface-hub:0.28.1 tree-sitter:0.20.4 rapidfuzz:3.9.7 sympy:1.13.1 networkx:3.2.1".split()
 pri={v:k for k,v in enumerate(sys_tags())}
 def work(s):
  n,v=s.split(':');d=info(f"https://pypi.org/pypi/{n}/{v}/json");opts=[]
  for x in d['urls']:
   if x['filename'].endswith('.whl'):
    ts=set(parse_wheel_filename(x['filename'])[3])&pri.keys()
    if ts:opts.append((min(pri[t] for t in ts),x['filename'],x))
  _,name,x=min(opts);path=urlsplit(x['url']).path
  links=[b+path for b in ['https://pypi.tuna.tsinghua.edu.cn','https://mirrors.bfsu.edu.cn/pypi/web','https://files.pythonhosted.org','https://mirrors.nju.edu.cn/pypi/web']]
  pull(links,'wheels/'+name,x['size'],x['digests']['sha256'],4)
 with cf.ThreadPoolExecutor(5) as ex:
  for f in cf.as_completed([ex.submit(work,s) for s in specs]):
   try:f.result()
   except Exception as e:print(repr(e),flush=True)
def data():
 import json
 lst=json.load(open('assets/cceval_listing.json')); x=next(v for v in lst if v['path'].endswith('.parquet'))
 u='/datasets/nov3630/Data4RLCoder/resolve/main/'+x['path']
 pull(['https://hf-mirror.com'+u,'https://huggingface.co'+u,'https://hf-mirror.com'+u+'?download=true'],'assets/test.parquet',x['size'],x['lfs']['oid'],16)
def rr():
 x=next(v for v in info('https://hf-mirror.com/api/models/nov3630/RLRetriever/tree/main') if v['path'].endswith('.bin'))
 u='/nov3630/RLRetriever/resolve/main/'+x['path']
 pull(['https://hf-mirror.com'+u,'https://huggingface.co'+u,'https://hf-mirror.com'+u+'?download=true'],'assets/RLRetriever/'+x['path'],x['size'],x['lfs']['oid'],16)
def torchbundle():
 suffix='/torch-2.0.1%2Bcu118-cp310-cp310-linux_x86_64.whl'
 sources=['https://download.pytorch.org/whl/cu118','https://mirrors.nju.edu.cn/pytorch/whl/cu118','https://mirror.sjtu.edu.cn/pytorch-wheels/cu118']
 pull([b+suffix for b in sources],'tmp/bundle/torch-2.0.1+cu118-cp310-cp310-linux_x86_64.whl',2267321259,None,26)
if __name__=='__main__':globals()[sys.argv[1]]()
