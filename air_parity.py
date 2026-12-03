"""Compare the cached harness against the unmodified upstream retrieval and prompt on released cases."""
import copy
import gzip
import hashlib
import json
from air_rank import ROOT,OUT,STAGE,TARGETS,get_tokenizer,load_snt_transformer,StructRetriever,const,prompts
from database import Database
import torch

def main():
    torch.set_num_threads(2)
    const.REPOS_ROOT=str(STAGE/"air-repositories")
    tok=get_tokenizer(str(ROOT/"assets/Qwen2.5-Coder-7B"))
    enc=load_snt_transformer("/dev/shm/air-models/unixcoder-base")
    retr=StructRetriever(tok,enc,TARGETS,"llm","python")
    db=Database(tok,enc,800,use_cache=True,skelton=True,lang="python")
    recovered={}
    for p in OUT.glob("cceval_demo_*.jsonl.gz"):
        with gzip.open(p,"rt") as f:
            for row in map(json.loads,f):recovered[row["id"]]=row
    path=STAGE/"AIRCoder/datasets/cceval/line_completion-pred_df.jsonl"
    report=[]
    for row in map(json.loads,path.read_text().splitlines()):
        tid=row["metadata"]["task_id"];other=recovered[tid]
        db.set_repo(row["metadata"]["repository"])
        db.update_infile_context(row,False,False)
        slices=db.get_filtered_slices_by_sample(row)
        ranked=retr.query(slices,row)[:10]
        row["rags"]=ranked;generated=prompts.build_rag_prompt(row,10,tok,8000)
        ids=[c["id"] for c in ranked]
        report.append(dict(id=tid,ranked=ids,cache=other["ranked"],matched=generated==other["arms"]["air"],
                           upstream_sha256=hashlib.sha256(generated.encode()).hexdigest(),
                           cached_sha256=hashlib.sha256(other["arms"]["air"].encode()).hexdigest()))
    (ROOT/"results/air_upstream_parity.json").write_text(json.dumps(report,indent=2))
    print("upstream ranking",sum(x["ranked"]==x["cache"] for x in report),"prompt identical",sum(x["matched"] for x in report),"/",len(report))
    if not all(x["matched"] and x["ranked"]==x["cache"] for x in report):raise RuntimeError("investigate upstream parity")
if __name__=="__main__":main()
