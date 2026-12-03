"""Measure ranged transfer throughput to select a package mirror for this machine."""
from concurrent.futures import ThreadPoolExecutor
import json,subprocess,time
from pathlib import Path
w=next(x for x in json.loads(Path("results/air_wheels.json").read_text()) if "/torch-2.8.0-" in x["url"])
path=w["url"].split(".org")[1]
bases=["https://files.pythonhosted.org","https://mirrors.tuna.tsinghua.edu.cn/pypi/web","https://mirrors.bfsu.edu.cn/pypi/web","https://repo.huaweicloud.com/repository/pypi","https://mirrors.cloud.tencent.com/pypi","https://mirrors.sjtug.sjtu.edu.cn/pypi/web","https://mirrors.aliyun.com/pypi","https://mirror.nju.edu.cn/pypi/web"]
def check(b):
    import os
    url=b+path+"?airpart=9000000"
    p=subprocess.run(["curl","-sLS","--range","9000000-10048575","--max-time","15","-o",os.devnull,"-w","%{http_code} %{size_download} %{speed_download}",url],capture_output=True)
    print(b,p.stdout.decode(),flush=True)
with ThreadPoolExecutor(len(bases)) as pool:list(pool.map(check,bases))
