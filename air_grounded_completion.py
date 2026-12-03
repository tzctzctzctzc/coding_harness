"""Complete an API statement from the visible prefix, two prepared prompts, and project source."""
from collections import Counter
from contextlib import aclosing
from time import perf_counter

from air_call_suffix import Request,lex
from air_call_validation import candidate_calls
from air_output_policy import CALL,DECL,variants
from air_repo_open_call_budget import complete_call,open_call


class GroundedCompletion:
    def __init__(self,engine,tokenizer,declarations,source_indices,use_sites):
        self.engine=engine
        self.tokenizer=tokenizer
        self.declarations=declarations
        self.source_indices=source_indices
        self.use_sites=use_sites

    async def complete(self,repo,path,left,primary,alternative,mode,request_id):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        cap=48 if mode in ("fixed48","alternative48") else 96
        adaptive=mode in ("adaptive","adaptive_retry")
        declarations=self.declarations[repo]
        local_symbols=set(DECL.findall(left))
        def extract(text): return variants(text,left,path,declarations,"",None)["repo_call"]
        sampling=SamplingParams(temperature=0,max_tokens=cap,output_kind=RequestOutputKind.CUMULATIVE)
        count=0;lines_seen=0;allow=None;raw="";stop="engine";first=None
        begin=perf_counter()
        async with aclosing(self.engine.generate(primary,sampling,request_id=request_id)) as stream:
            async for event in stream:
                if not event.outputs: continue
                output=event.outputs[0]
                count=len(output.token_ids)
                if count and first is None: first=perf_counter()-begin
                raw=output.text
                if not adaptive: continue
                if allow is None and count>=48:
                    boundary=raw if count==48 else self.tokenizer.decode(output.token_ids[:48],skip_special_tokens=True)
                    allow=open_call(extract(boundary))
                    if not allow:
                        stop="budget";raw=boundary
                        await self.engine.abort(request_id)
                        break
                lines=raw.count("\n")
                if lines>lines_seen:
                    lines_seen=lines
                    call=complete_call(extract(raw),require_newline=True)
                    if call and any(n in local_symbols or declarations.get(n,set())-{path} for n in CALL.findall(call)):
                        stop="closed_call"
                        await self.engine.abort(request_id)
                        break
        assert count and first is not None
        prediction=extract(raw)
        before=perf_counter()
        borrowed=False
        if count==cap and open_call(prediction):
            words=[w[0] for w in lex(prediction)]
            if len(words)>=8:
                q=Request(path,prediction,words,0,Counter(),{})
                self.source_indices[repo].query(q,left)
                if len(q.endings)==1:
                    prediction=next(iter(q.endings))
                    borrowed=True
        source_seconds=perf_counter()-before
        emitted=count;requested=False;selected=False
        if mode.endswith("_retry") and not candidate_calls(prediction)[0]:
            requested=True
            alt=await self.complete(repo,path,left,alternative,None,"alternative48",request_id+"-retry")
            emitted+=alt["emitted"]
            source_seconds+=alt["source_seconds"]
            selected=self.use_sites[repo].supported(candidate_calls(alt["text"])[1],path,left,declarations)
            if selected: prediction=alt["text"]
        return dict(text=prediction,seconds=perf_counter()-begin,ttft=first,source_seconds=source_seconds,
                    borrowed=borrowed,emitted=emitted,first_emitted=count,requested=requested,
                    alternate_selected=bool(selected),stop=stop)
