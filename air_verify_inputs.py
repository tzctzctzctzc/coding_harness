"""Check equal input lengths, empty suffix markers, and cross-file evidence before inference."""
import gzip,json
from collections import Counter
from air_study import ROOT,same_length_cursor,copy_constraint,insert_witness
from air_chunks import dataset
from transformers import AutoTokenizer
import xgrammar as xgr

def main():
    tok=AutoTokenizer.from_pretrained(ROOT/"assets/Qwen2.5-Coder-7B")
    files={r["metadata"]["task_id"]:r["metadata"]["file"] for r in dataset("cceval")}
    results=Counter();wit={r["id"]:r for r in map(json.loads,(ROOT/"results/air_witness_dev.jsonl").read_text().splitlines())}
    for row in wit.values():
        regex=copy_constraint(row["copy"])
        if regex:
            xgr.Grammar.from_regex(regex);results["verified_copy_regex"]+=1
    for p in (ROOT/"results/air_rank_official").glob("cceval_dev_*.jsonl.gz"):
        with gzip.open(p,"rt") as f:
            for row in map(json.loads,f):
                for arm in ("air","joint"):
                    ids=same_length_cursor(tok,row["arms"][arm],files[row["id"]],row["meta"]["tokens"][arm])["prompt_token_ids"]
                    assert ids[-2:]==tok.convert_tokens_to_ids(["<|fim_suffix|>","<|fim_middle|>"])
                    results["equal_length_"+arm]+=1
    with gzip.open(ROOT/"results/air_compact/cceval_dev_inputs.jsonl.gz","rt") as f:
        for row in map(json.loads,f):
            value=row["arms"]["compact_fim_joint"]
            text=insert_witness(tok,value["text"],files[row["id"]],wit[row["id"]]["hints"])
            if isinstance(text,dict):
                assert len(text["prompt_token_ids"])==value["n"]
                results["equal_length_witness"]+=1
    (ROOT/"results/air_equal_length_audit.json").write_text(json.dumps(results,indent=2))
    print(results)
if __name__=="__main__":main()
