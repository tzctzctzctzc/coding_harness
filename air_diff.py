"""Locate the first divergence between cached and upstream inputs or embeddings."""
import gzip
import pickle
import numpy as np
from air_parity import *
from air_rank import CACHE
from pathlib import Path
import torch
def main():
    repo="turboderp-exllama-a544085"
    p=next(Path("cache/slices").rglob(repo+".pkl"));ref=pickle.load(p.open("rb"))
    dr=torch.load(next(Path("cache/slices-dense").rglob(repo+".pt")),weights_only=False)
    sr=torch.load(next(Path("cache/slices-struct-dense").rglob(repo+".pt")),weights_only=False)
    with gzip.open(CACHE/(repo+".pkl.gz"),"rb") as f:sl,q=pickle.load(f)
    v=np.load(OUT/"emb"/(repo+".npz"))
    def key(s):return s["metadata"]["file"],s["metadata"]["start_line_no"],tuple(s["input_ids"])
    our={key(s):i for i,s in enumerate(sl)}
    print("ids",len(ref),len(sl),sum(key(s) in our for s in ref))
    for k,tab in [("emb",dr),("struct_emb",sr)]:
        vals=[np.abs(x[k]-v[k][our[key(x)]]).max() for x in tab if key(x) in our]
        print(k,np.max(vals),np.median(vals),sum(d>0 for d in vals))
    for r in json.load(open("results/air_upstream_parity.json")):
        if not r["matched"]:print("mismatch",r)
if __name__=="__main__":main()
