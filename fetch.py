import subprocess,json,concurrent.futures,urllib.request,pathlib,time
root=pathlib.Path("assets")
def get(url,dst,size=0):
 dst=pathlib.Path(dst);dst.parent.mkdir(parents=True,exist_ok=True)
 if dst.is_file() and dst.stat().st_size and (not size or dst.stat().st_size==size): return
 tmp=dst.with_suffix(dst.suffix+".part")
 for i in range(3):
  p=subprocess.run(["curl","-fL","-sS","--connect-timeout","12","--max-time","500","--retry","2","-o",str(tmp),url],capture_output=True)
  if not p.returncode and tmp.exists() and (not size or tmp.stat().st_size==size):
   tmp.replace(dst);print("OK",dst,dst.stat().st_size,flush=True);return
  print("RETRY",dst,p.stderr[-160:],tmp.stat().st_size if tmp.exists() else 0,flush=True)
 raise RuntimeError(url)
def qwen(model):
 url="https://www.modelscope.cn/api/v1/models/Qwen/"+model+"/repo/files?Revision=master&Recursive=true"
 files=json.loads(subprocess.check_output(["curl","-fsSL","--retry","3",url]))["Data"]["Files"]
 return [("https://www.modelscope.cn/models/Qwen/"+model+"/resolve/master/"+x["Path"],root/model/x["Path"],x["Size"]) for x in files if x["Path"].endswith((".safetensors",".json",".txt")) and "/" not in x["Path"]]
def run():
 dl=[("https://hf-mirror.com/datasets/nov3630/Data4RLCoder/resolve/main/"+x["path"],root/pathlib.Path(x["path"]).name,x["size"]) for x in json.load(open(root/"cceval_listing.json"))]
 dl += [("https://hf-mirror.com/nov3630/RLRetriever/resolve/main/"+x["rfilename"],root/"RLRetriever"/x["rfilename"],0) for x in json.load(open(root/"retriever_listing.json"))["siblings"] if x["rfilename"].endswith((".bin",".json",".txt"))]
 with concurrent.futures.ThreadPoolExecutor(14) as pool:
  fs=[pool.submit(get,*t) for t in dl]
  for m in ["Qwen2.5-Coder-1.5B","Qwen2.5-Coder-7B"]:
   fs.extend(pool.submit(get,*t) for t in qwen(m))
  for f in concurrent.futures.as_completed(fs):
   try:f.result()
   except Exception as e:print("ERROR",str(e),flush=True)
if __name__=="__main__":run()
