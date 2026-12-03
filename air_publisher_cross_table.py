"""Apply the CrossCodeEval publisher's full postprocessor to the four frozen model pairs."""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import air_benchmark_score as publisher
from air_compare import cluster_interval
from air_prefix_recovery import model_drafts
from air_table1 import RESULTS,read


def worker(newline_only=False):
    publisher.initialize()
    if os.name=="nt":
        import eval_utils
        native=eval_utils.get_ast.__wrapped__
        def checked(*args):
            start=time.perf_counter()
            parsed=native(*args)
            assert time.perf_counter()-start<5
            return parsed
        eval_utils.get_ast=checked
    evaluate = publisher.evaluate
    if newline_only:
        import eval_utils

        def at_newlines(prompt, completion, parser):
            # The publisher returns a prefix only immediately before a newline.
            for end, char in enumerate(completion):
                if char == '\n' and end and eval_utils.is_parse_valid(parser, prompt + completion[:end]):
                    return completion[:end].rstrip()
            return completion

        eval_utils.get_python_one_statement = at_newlines
        evaluate = lru_cache(maxsize=None)(evaluate)
    items=json.load(sys.stdin)
    print(json.dumps([[i,evaluate(("cceval",i,a)),evaluate(("cceval",i,b))] for i,a,b in items]))


def process_batch(batch,newline_only=False):
    args=[sys.executable,"-X","utf8",__file__,"--worker"]
    if newline_only:
        args.append("--newline-only")
    proc=subprocess.run(args,input=json.dumps(batch),
                        capture_output=True,encoding="utf8")
    if proc.returncode:
        if len(batch)>20 and proc.returncode in (3221225477,-1073741819):
            mid=len(batch)//2
            return process_batch(batch[:mid],newline_only)+process_batch(batch[mid:],newline_only)
        raise RuntimeError((len(batch),proc.returncode,proc.stderr[-800:]))
    return json.loads(proc.stdout.splitlines()[-1])


def run():
    from air_multimodel_table1 import references,write_json
    refs=references("cceval")
    panel=read("larger_panel_ids.json")["cceval"]
    dev_repos={refs[i]["metadata"]["repository"] for i in panel["dev"]}
    table={}
    for model in read("air_unified_table.json")["table"]:
        output=model_drafts(model,"cceval")
        assert set(output)==set(refs)
        records=[(i,output[i][1],output[i][0]) for i in refs]
        batches=[records[j:j+256] for j in range(0,len(records),256)]
        with ThreadPoolExecutor(max_workers=3) as pool:
            scored={i:(a,b) for block in pool.map(process_batch,batches) for i,a,b in block}
        assert set(scored)==set(refs)
        result={}
        for label,ids in (("full",list(refs)),("outside_development_repos",[
                i for i,q in refs.items() if q["metadata"]["repository"] not in dev_repos])):
            groups={}
            for i in ids:
                repo=refs[i]["metadata"]["repository"]
                g=groups.setdefault(repo,[0,0])
                g[0]+=1
                g[1]+=scored[i][1]-scored[i][0]
            a=sum(scored[i][0] for i in ids)
            b=sum(scored[i][1] for i in ids)
            result[label]=dict(n=len(ids),repos=len(groups),air_correct=a,our_correct=b,
                               air_em=100*a/len(ids),our_em=100*b/len(ids),
                               gain_pp=100*(b-a)/len(ids),repo_ci95=cluster_interval(list(groups.values())))
        table[model]=result
        print(model,result["full"],flush=True)
        write_json(RESULTS/"air_publisher_cross_table.json",table)


if __name__=="__main__":
    if "--worker" in sys.argv: worker("--newline-only" in sys.argv)
    else: run()
