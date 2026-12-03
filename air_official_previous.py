"""Fill the official 1k retrieval allowance with code preceding the released local window."""
import gzip
import json
from pathlib import Path
from air_official_pack import OUT,ASSETS,records,token_setup
from tokenizers import Tokenizer

def main():
    tok,encode,mark=token_setup()
    cap=Tokenizer.from_file(str(ASSETS/"codegen_tokenizer/tokenizer.json"))
    source=Path(__file__).resolve().parent/"air_source/air-repositories"
    meta={r["id"]:r for r in records(ASSETS/"official_cursors_1k.jsonl")}
    folder=OUT/"previous_context";folder.mkdir(exist_ok=True)
    seen=changed=0
    for pack in sorted(OUT.glob("repoapi_*.jsonl.gz")):
        files={};dest=folder/pack.name;tmp=dest.with_suffix(".tmp")
        with gzip.open(pack,"rt") as stream,gzip.open(tmp,"wt",compresslevel=2) as f:
            for r in map(json.loads,stream):
                m=meta[r["id"]];p=tuple(m["file"]);start=m["start"]
                if p not in files:files[p]=(source.joinpath(*p)).read_text(encoding="utf8").splitlines()
                assert 0<=start<=m["line"]<=len(files[p])
                current=[mark("fim_prefix")]+encode(m["left"].rstrip("\n")+"\n")+[mark("fim_suffix"),mark("fim_middle")]
                budget=min(1000,max(0,len(r["arms"]["rg1"])-len(current)))
                # A RepoCoder source window from the current file is eligible when its end is at or before context_start_lineno.
                past="\n".join(files[p][:start])
                before=encode(past+"\n")[-budget:] if past and budget else []
                while before:
                    excess=len(cap.encode(tok.decode(before),add_special_tokens=False).ids)-1000
                    if excess<=0:break
                    before=before[max(1,excess//2):]
                if before:
                    # Keep the original sparse cross-file evidence in whatever retrieval space is left.
                    retained=r["arms"]["cursor_rg1"][:-len(current)] if len(current)<len(r["arms"]["cursor_rg1"]) else []
                    room=max(0,budget-len(before))
                    cross=retained[-room:] if room else []
                    while cross and len(cap.encode(tok.decode(cross+before),add_special_tokens=False).ids)>1000:cross=cross[min(8,len(cross)):]
                    ids=cross+current[:1]+before+current[1:]
                else:ids=r["arms"]["cursor_rg1"]
                assert len(ids)<=len(r["arms"]["rg1"]) and len(ids)+100<=2048
                changed+=ids!=r["arms"]["cursor_rg1"];seen+=1
                f.write(json.dumps(dict(id=r["id"],ids=ids,prior_end=start,cursor=m["line"],prior_tokens=len(before)))+"\n")
        tmp.replace(dest)
    assert seen==1600;print("official predecessor windows",seen,"changed",changed,flush=True)
if __name__=="__main__":main()
