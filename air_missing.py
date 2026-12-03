"""Evaluate the declared local-only fallback for benchmark queries whose repository no longer resolves."""
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from air_chunks import ROOT,dataset
from air_score import score

def main(engine=None):
    from air_chunks import use_chunk_parser
    use_chunk_parser()
    import air_rank
    from database import Database
    from utils_transformer import get_tokenizer
    from vllm import LLM,SamplingParams
    from astchunk.astchunk_builder import ASTChunkBuilder
    absent=set(json.loads((ROOT/"results/air_source_validation.json").read_text())["missing_tasks"])
    samples=[s for s in dataset("cceval") if s["metadata"]["task_id"] in absent]
    tok=get_tokenizer(str(ROOT/"assets/Qwen2.5-Coder-7B"))
    chunker=ASTChunkBuilder(tok,max_chunk_size=800,language="python",metadata_template="default")
    prompts=[]
    for r in samples:
        blind={"prompt":r["prompt"],"metadata":{"file":r["metadata"]["file"]}}
        Database.update_infile_context(SimpleNamespace(ast_chunker=chunker),blind,False)
        text=tok.decode(blind["prompt_input_ids"]);assert len(tok(text)["input_ids"])<=8000
        prompts.append(text)
    dest=ROOT/"results/air_missing_fallback_predictions.jsonl"
    if dest.exists():raise FileExistsError(dest)
    execution=os.environ.get("AIR_EXECUTION","eager")
    if engine is not None:
        assert execution=="upstream"
    elif execution=="upstream":
        from generator import Generator
        gen=Generator(str(ROOT/"assets/Qwen2.5-Coder-7B"))
        if gen.backend!="vllm":raise RuntimeError("upstream generator failed")
        engine=gen.llm
    else:
        engine=LLM(model=str(ROOT/"assets/Qwen2.5-Coder-7B"),dtype="bfloat16",max_model_len=10000,gpu_memory_utilization=.72,max_num_seqs=64,enforce_eager=True)
    responses=engine.generate(prompts,SamplingParams(temperature=0,max_tokens=48),use_tqdm=False)
    rows=[]
    for r,tx,t in zip(samples,responses,prompts):
        output=tx.outputs[0]
        rows.append(dict(id=r["metadata"]["task_id"],repo=r["metadata"]["repository"],text=output.text,execution=execution,
            em=score(r["groundtruth"],output.text),input_tokens=len(tx.prompt_token_ids),output_tokens=len(output.token_ids),prompt_sha256=hashlib.sha256(t.encode()).hexdigest()))
    tmp=dest.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r)+"\n" for r in rows));tmp.replace(dest)
    print("shared source failure fallback",sum(r["em"] for r in rows),"/",len(rows))
if __name__=="__main__":main()
