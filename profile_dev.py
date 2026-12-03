"""A development-only coverage check. Gold labels are used only for diagnostics."""
import sys,json,re,ast
from pathlib import Path
from collections import Counter
import pyarrow.parquet as pq
from api_context import catalog
from analog import retrieve
from prepare import RESULTS

def main(parquet):
    dev=set(json.load(open(RESULTS/"manifest.json"))["dev"])
    out=Counter(); n=0
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=64):
        for r in batch.to_pylist():
            if r["task_id"] not in dev:continue
            n+=1
            files=[x for x in r["crossfile_context"] if x["path"]!=r["path"]]
            entry={"left":r["left_context"],"right":r["right_context"]}
            gold=r["groundtruth"].strip()
            m=re.match(r"([A-Za-z_]\w*)",gold)
            if not m:continue
            ident=m.group(1)
            out["starts_with_identifier"]+=1
            if re.match(r"[A-Za-z_]\w*\s*\(",gold):out["starts_with_call"]+=1
            if entry["left"].rstrip().endswith("."):out["receiver_cursor"]+=1
            normal=re.compile(r"(?<!def )\b"+re.escape(ident)+r"\s*\(")
            has=any(any(not l.lstrip().startswith(("#","def ","async def ","class ")) and normal.search(l) for l in x["text"].splitlines()) for x in files)
            out["gold_identifier_seen_as_call"]+=has
            cat,names=catalog(entry,files)
            out["bound_catalog"]+=bool(names)
            out["gold_member_in_resolved_class_or_module"]+=ident in names
            out["first_catalog_name_correct"]+=bool(names) and names[0]==ident
            out["gold_callsite_and_resolved_binding"]+=has and ident in names
    print(n,dict(out),flush=True)
if __name__=="__main__":main(Path(sys.argv[1]))

