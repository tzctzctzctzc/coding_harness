"""Prepare tokenizer-specific AIRCoder-R retrieval and paired harness inputs."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import os

from air_chunks import ROOT, STAGE, use_chunk_parser
from air_multimodel_table1 import (
    EXPECTED, FIM, MODEL_ROOT, OUTPUT, TAGS, assignment, fallback_row, make_row, references, visible_query,
)
from air_table1 import read


def repo_cases():
    absent = set(read("air_source_validation.json")["missing_tasks"])
    panels = read("larger_panel_ids.json")
    result = {}
    for tag in TAGS:
        by_repo = defaultdict(list)
        for tid,row in references(tag).items():
            by_repo[row["metadata"]["repository"]].append(row)
        panel = set(panels[tag]["dev"]) | set(panels[tag]["confirm"])
        result[tag] = sorted(by_repo.items(), key=lambda entry: not any(
            r["metadata"]["task_id"] in panel for r in entry[1]))
    return result, absent


def setup(model):
    use_chunk_parser()
    from air_rank import Database, const, get_tokenizer, torch

    torch.set_num_threads(int(os.getenv("OMP_NUM_THREADS","2")))
    const.REPOS_ROOT = str(STAGE/"air-repositories")
    tok = get_tokenizer(str(MODEL_ROOT/model))
    return tok, Database(tok, None, 800, use_cache=True, skelton=False, lang="python")


def prewarm(model, index=0, workers=1):
    _, db = setup(model)
    groups, absent = repo_cases()
    for tag in TAGS:
        for n,(repo, queries) in enumerate(groups[tag],1):
            if (n-1) % workers != index:
                continue
            if all(q["metadata"]["task_id"] in absent for q in queries):
                continue
            db.set_repo(repo)
            if n % 32 == index or tag=="repoapi":
                print(model, "chunked", tag, n, len(groups[tag]), "worker", index, flush=True)


def structure(chunk):
    metadata = chunk["metadata"]
    return str({"file": metadata["file"], "ancestors": metadata["ancestors"],
                "local_definitions": metadata["struct_context"]})


def reusable_vectors(repo, tokenizer, limit):
    from air_rank import torch

    result = {}
    base = ROOT / "cache/slices-struct-dense/Qwen2.5-Coder-7B-slice_size800/unixcoder-base"
    cache = base / (repo+".pt")
    if cache.is_file():
        for s in torch.load(cache, weights_only=False, map_location="cpu"):
            result[tokenizer.decode(s["input_ids"][:limit])] = s["emb"]
            result[structure(s)] = s["struct_emb"]
    return result


def attach_vectors(chunks, tok, model, old, limit, repo):
    reused = reusable_vectors(repo,old,limit)
    code = [tok.decode(chunk["input_ids"][:limit]) for chunk in chunks]
    struct = [structure(chunk) for chunk in chunks]
    missing = [text for text in dict.fromkeys(code+struct) if text not in reused]
    if missing:
        vectors = model.encode(missing,batch_size=10,convert_to_tensor=True,show_progress_bar=False).cpu().numpy()
        reused.update(zip(missing,vectors))
    for chunk,text,context in zip(chunks,code,struct):
        chunk["emb"] = reused[text]
        chunk["struct_emb"] = reused[context]
    return len(missing), len(code)+len(struct)


def model_format(model,tok):
    prefix,suffix,middle = [tok.convert_tokens_to_ids(token) for token in FIM[model]]
    assert all(v is not None and v!=tok.unk_token_id for v in (prefix,suffix,middle))
    enc = lambda text: tok.encode(text, add_special_tokens=False)
    assert all(enc(token)==[value] for token,value in zip(FIM[model],(prefix,suffix,middle)))
    file_mark = tok.convert_tokens_to_ids("<file_sep>")
    if file_mark is None or file_mark==tok.unk_token_id:
        file_mark = None
    def section(path,body):
        title = [file_mark]+enc(path+"\n") if file_mark is not None else enc("# "+path+"\n")
        return title+body+enc("\n")
    return enc, section, prefix, [suffix,middle]


def candidate(tag, model, tok, ref, baseline, ranked, raw, members, joint):
    from air_native import source_windows

    enc, section, prefix, fim_tail = model_format(model,tok)
    m = ref["metadata"]
    filename, left, repo = (m["file"],ref["prompt"],m["repository"])
    marker = "\n'''\n# "+filename+"\n"
    external = baseline.rsplit(marker,1)[0]
    n = len(tok(baseline)["input_ids"])
    assert 0 < n <= 8000
    if tag == "repoapi":
        # Same long visible prefix budget and evidence placement as the frozen 7B arm.
        old_head = enc(marker)
        cursor = enc(left+"\n")[-max(1,min(6144,n-1000)):]
        local = old_head + [prefix] + cursor + fim_tail
        if len(local)>n:
            cursor = cursor[-max(1,n-len(old_head)-3):]
            local = old_head + [prefix] + cursor + fim_tail
        room = max(0,n-len(local))
        old = tok.encode(external,add_special_tokens=True)
        ids = (old[-room:] if room else []) + local
    else:
        head = tok.encode("# "+repo+"\n",add_special_tokens=True)
        local_header = section(filename,[])[:-len(enc("\n"))]+[prefix]
        max_visible = min(2200,max(1,(n-len(head)-len(local_header)-len(fim_tail))*2//3))
        local = local_header+enc(left)[-max_visible:]+fim_tail
        room = n-len(head)-len(local)
        assert room >= 0
        real = []
        for name, body in source_windows(raw,left,filename,members):
            if len(real)>=min(2000,room//2):
                break
            real += section(name,enc(body)[:650])
        quoted = joint.rsplit(marker,1)[0]
        hint = quoted.rsplit("# Repository context\n",1)[1] if "# Repository context\n" in quoted else ""
        extra = section("Repository context",enc(hint)[:360]) if hint else []
        additions = (real[:min(1900,room//2)]+extra)[:min(room,2400)]
        budget = room-len(additions)
        kept = []
        for entry in ranked:
            if not budget:
                break
            body = tok.decode(entry["input_ids"],skip_special_tokens=True)
            block = section(entry["metadata"]["file"],enc(body))[:budget]
            kept.append(block)
            budget -= len(block)
        more = enc(baseline)[:budget]
        ids = head+more+[v for block in reversed(kept) for v in block]+additions+local
        assert len(ids) == n
    assert ids[-2:] == fim_tail and 0 < len(ids) <= n
    return assignment({"prompt_token_ids":ids},len(ids))


def prepare(model):
    tok,db = setup(model)
    from air_rank import (
        StructRetriever, TARGETS, get_max_input_len, get_tokenizer, lines, load_snt_transformer, prompts,
        repo_files, torch, variants,
    )
    torch.cuda.set_per_process_memory_fraction(.055)
    old = get_tokenizer(str(ROOT/"assets/Qwen2.5-Coder-7B"))
    encoder = load_snt_transformer(str(MODEL_ROOT/"unixcoder-base"))
    limit = get_max_input_len(encoder)//2
    encoder.max_seq_length = limit
    retriever = StructRetriever(tok,encoder,TARGETS,"llm","python")
    groups, absent = repo_cases()
    base = OUTPUT / model
    base.mkdir(parents=True,exist_ok=True)
    members = {r["id"]:r["members"] for r in lines(ROOT/"results/air_static_full.jsonl")}
    for tag in TAGS:
        refs = references(tag)
        dependencies = {r["id"]:r["pred_df"] for name in ("dev","confirm",tag)
                        for r in lines(ROOT/("results/air_df_"+name+".jsonl"))}
        stage = base / (tag+"_parts")
        stage.mkdir(exist_ok=True)
        for pos,(repo,items) in enumerate(groups[tag],1):
            shard = stage/(repo+".jsonl.gz")
            if shard.is_file():
                continue
            present = [ref for ref in items if ref["metadata"]["task_id"] not in absent]
            missing_vectors = all_vectors = 0
            files, content = [], {}
            if present:
                db.set_repo(repo)
                missing_vectors,all_vectors = attach_vectors(db.slices,tok,encoder,old,limit,repo)
                if tag=="cceval":
                    files = repo_files(repo,tag)
                    content = {file["path"]:file["text"] for file in files}
            temp = shard.with_suffix(".tmp")
            with gzip.open(temp,"wt",encoding="utf8",compresslevel=1) as out:
                for ref in items:
                    sample = visible_query(ref)
                    m = sample["metadata"]
                    tid = m["task_id"]
                    if tid in absent:
                        row = fallback_row(ref,db,tok)
                    else:
                        m["pred_df"] = dependencies[tid]
                        db.update_infile_context(sample,False,False)
                        allowed = db.get_filtered_slices_by_sample(sample)
                        ranked = retriever.query(allowed,sample)[:10]
                        base_text = prompts.build_rag_prompt(dict(sample,rags=ranked),len(ranked),tok,8000)
                        base_ids = tok(base_text)["input_ids"]
                        if len(base_ids)>8000:
                            base_ids = base_ids[-8000:]
                            base_text = tok.decode(base_ids)
                        control = assignment(base_text,len(tok(base_text)["input_ids"]))
                        joint = variants(tok,ranked,sample,ref["prompt"],files,tag)[0]["joint"] if tag=="cceval" else ""
                        method = candidate(tag,model,tok,ref,base_text,ranked,content,members.get(tid,[]),joint)
                        row = make_row(ref,control,method)
                        row["ranked_chunks"] = [r["id"] for r in ranked]
                    out.write(json.dumps(row,separators=(",",":"))+"\n")
            temp.replace(shard)
            print(model,tag,"prepared repositories",pos,len(groups[tag]),"examples",len(items),
                  "new embedding strings",missing_vectors,all_vectors,flush=True)
        target = base/(tag+"_inputs.jsonl.gz")
        tmp = target.with_suffix(".tmp")
        seen = set()
        with gzip.open(tmp,"wt",encoding="utf8",compresslevel=1) as out:
            for path in sorted(stage.glob("*.jsonl.gz")):
                with gzip.open(path,"rt",encoding="utf8") as stream:
                    for line in stream:
                        tid = json.loads(line)["id"]
                        assert tid not in seen
                        seen.add(tid)
                        out.write(line)
        assert seen==set(refs) and len(seen)==EXPECTED[tag]
        tmp.replace(target)
    print(model,"full paired inputs ready",flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("phase",choices=("prewarm","prepare"))
    cli.add_argument("model",choices=tuple(FIM))
    cli.add_argument("--index",type=int,default=0)
    cli.add_argument("--workers",type=int,default=1)
    args = cli.parse_args()
    if args.phase=="prewarm":
        assert 0 <= args.index < args.workers
        prewarm(args.model,args.index,args.workers)
    else:
        prepare(args.model)
