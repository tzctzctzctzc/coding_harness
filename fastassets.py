import concurrent.futures as cf, os, json, pathlib, time, requests, hashlib, subprocess, itertools, threading
from urllib.parse import quote
from requests.adapters import HTTPAdapter
root=pathlib.Path("assets")
block=8*1024*1024
pool=cf.ThreadPoolExecutor(32)
def info(url):
 for i in range(5):
  try:
   r=requests.get(url,timeout=20);r.raise_for_status();return r.json()
  except Exception as e:
   if i==4: raise
def download(url,path,size,sha=None):
 path=pathlib.Path(path)
 if path.is_file() and path.stat().st_size==size:return
 path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_name(path.name+".ranges")
 fd=os.open(tmp,os.O_RDWR|os.O_CREAT,0o644)
 os.ftruncate(fd,size)
 def fetch(offset):
  end=min(size,offset+block)-1
  for attempt in range(7):
   try:
    sep='&' if '?' in url else '?'
    req=url+sep+'piece='+str(offset)+'&try='+str(attempt)
    with requests.get(req,headers={"Range":f"bytes={offset}-{end}","Accept-Encoding":"identity"},stream=True,timeout=(18,35)) as r:
     if r.status_code==200 and offset==0 and end==size-1:pass
     elif r.status_code!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {offset}-{end}/'):raise ValueError((r.status_code,r.headers.get('Content-Range')))
     pos=offset
     for chunk in r.iter_content(262144):os.pwrite(fd,chunk,pos);pos+=len(chunk)
     if pos!=end+1:raise ValueError(pos)
    return
   except Exception as e:
    if attempt in (2,6):print("range retry",path.name,offset,str(e)[:120],flush=True)
    if attempt==6:raise
    time.sleep(.2+attempt)
 fs=[pool.submit(fetch,o) for o in range(0,size,block)]
 try:
  for f in cf.as_completed(fs):f.result()
 finally:os.close(fd)
 if sha:
  h=hashlib.sha256()
  with tmp.open("rb") as stream:
   for part in iter(lambda:stream.read(4*1024*1024),b""):h.update(part)
  if h.hexdigest()!=sha:raise ValueError("checksum "+path.name)
 os.replace(tmp,path);print("DONE",path,size,flush=True)
def hfparts():
 for x in json.load(open(root/"cceval_listing.json")):
  if x["path"].endswith("parquet"):yield ("https://hf-mirror.com/datasets/nov3630/Data4RLCoder/resolve/main/"+x["path"],root/"test.parquet",x["size"],x["lfs"]["oid"])
 for x in info("https://hf-mirror.com/api/models/nov3630/RLRetriever/tree/main"):
  if x['path'].endswith('.bin'):yield ("https://hf-mirror.com/nov3630/RLRetriever/resolve/main/"+x['path'],root/"RLRetriever"/x['path'],x['size'],x['lfs']['oid'])
def qparts(name):
 for x in info('https://www.modelscope.cn/api/v1/models/Qwen/'+name+'/repo/files?Revision=master&Recursive=true')["Data"]["Files"]:
  if x["Path"].endswith(".safetensors"):yield ("https://www.modelscope.cn/api/v1/models/Qwen/"+name+"/repo?Revision=master&FilePath="+x['Path'],root/name/x["Path"],x["Size"],x["Sha256"])
def tor():
 data=info("https://pypi.org/pypi/torch/2.5.1/json")
 todo=[("torch",data)]
 for req in data['info']['requires_dist']:
  if req.startswith("nvidia-"):
   a,b=req.split(';')[0].strip().split('==');todo.append((a,info("https://pypi.org/pypi/"+a+"/"+b+"/json")))
 for name,data in todo:
  f=next(f for f in data['urls'] if 'x86_64' in f['filename'] and 'manylinux' in f['filename'] and (('cp310-cp310' in f['filename']) if name=='torch' else 'py3' in f['filename']))
  yield (f['url'],"wheels/"+f['filename'],f['size'],f['digests']['sha256'])
def launch(factory):
 try:
  for item in factory(): 
   try:download(*item)
   except Exception as e:print("asset failed",item[1],repr(e),flush=True)
 except Exception as e:print("metadata failed",repr(e),flush=True)
if __name__=="__main__":
 with cf.ThreadPoolExecutor(4) as jobs:
  for f in [hfparts,lambda:qparts('Qwen2.5-Coder-1.5B'),tor,lambda:qparts('Qwen2.5-Coder-7B')]:jobs.submit(launch,f)
