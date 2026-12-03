"""Reuse exact RLCoder candidate strings and omit attention-masked right padding during inference."""
from collections import OrderedDict
import hashlib
import numpy as np
import torch
from prepare import ASSETS
from retriever import tokenize
from datasets import CodeBlock

class CachedRanker:
    def __init__(self,retriever,batch=24,capacity=85000):
        self.model=retriever; self.tok=retriever.tokenizer; self.batch=batch; self.capacity=capacity
        self.cache=OrderedDict()
        self.special=self.tok.convert_tokens_to_ids([self.tok.cls_token,"<encoder-only>",self.tok.sep_token])
    def encode(self,strings):
        keys=[hashlib.sha256(s.encode()).digest() for s in strings]
        missing={k:t for k,t in zip(keys,strings) if k not in self.cache}
        if missing:
            nonpad=self.tok(list(missing.values()),add_special_tokens=False,max_length=508,truncation=True)["input_ids"]
            rows={k:self.special+ids+[self.tok.sep_token_id] for k,ids in zip(missing,nonpad)}
            ordered=sorted(rows,key=lambda k:len(rows[k]))
            with torch.inference_mode():
                for pos in range(0,len(ordered),self.batch):
                    group=ordered[pos:pos+self.batch];width=max(len(rows[k]) for k in group)
                    ids=torch.tensor([rows[k]+[self.tok.pad_token_id]*(width-len(rows[k])) for k in group],device="cuda")
                    vec=self.model(ids).cpu().numpy()
                    for k,v in zip(group,vec):self.cache[k]=v.copy()
        arr=np.stack([self.cache[k] for k in keys])
        for k in keys:self.cache.move_to_end(k)
        while len(self.cache)>self.capacity:self.cache.popitem(last=False)
        return arr
    def retrieve(self,queries,groups,topk):
        with torch.inference_mode():
            ids=[tokenize(q,self.tok,256,True) for q in queries]
            qs=self.model(torch.tensor(ids,device="cuda")).cpu().numpy()
        flat=[str(b) for g in groups for b in g]
        docs=self.encode(flat)
        results=[];start=0
        for q,group in zip(qs,groups):
            seg=docs[start:start+len(group)]
            scores=seg @ q
            rank=scores.argsort()[-topk:][::-1]
            got=[group[i] for i in rank]
            results.append(got)
            start+=len(group)
        return results

