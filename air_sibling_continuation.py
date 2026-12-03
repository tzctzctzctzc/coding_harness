"""Align a cursor with sibling implementations, using only other files or its visible prefix."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
from zipfile import ZipFile

from air_adapt_calls import TOKEN, substitute
from air_chunks import STAGE, dataset
from air_table1 import RESULTS, read


def shape(tokens):
    return tuple("str" if s.startswith(('"', "'")) else "num" if s[0].isdigit() else s for s in tokens)


def words(value):
    return set(re.findall("[A-Za-z]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", value).lower()))


def parse(text):
    result = []
    owner = ""
    for number, line in enumerate(text.splitlines()):
        code = line.strip()
        if not code or code.startswith("#") or len(code) > 512:
            continue
        header = re.match(r"(?:async\s+)?(?:def|class)\s+(\w+)", code)
        if header:
            owner = header[1]
        tokens = tuple(t for t in TOKEN.findall(code) if not t.startswith("#"))
        if tokens:
            result.append((number, tokens, shape(tokens), owner))
    return result


def similar(a, b):
    if a == b:
        return 1.0
    if min(len(a), len(b)) < max(len(a), len(b)) * .55:
        return 0.
    return sum((Counter(a) & Counter(b)).values()) / max(len(a), len(b))


def proposals(left, file, cache, index):
    query = parse(left)
    if not query:
        return []
    _, last, key, owner = query[-1]
    hits = Counter()
    keys = {("line", key), ("owner", owner, key[-1])}
    keys.update(("end", token, key[-1]) for token in key if token.isidentifier() and len(token)>2)
    for k in keys:
        matches = index.get(k, ())
        if len(matches) <= 1200:
            for path, pos in matches:
                if path != file:
                    hits[path, pos] += 1
    local = left.splitlines()
    for pos in range(max(0, len(query)-1000), len(query)-1):
        if query[pos][2][-1] == key[-1]:
            hits[file,pos] += 1
    ranked = {}
    for (path, pos), _ in sorted(hits.items(), key=lambda x:(-x[1],x[0]))[:320]:
        lines, parsed = (local, query) if path == file else cache[path]
        _, old, old_key, old_owner = parsed[pos]
        match = similar(key, old_key)
        if match < .62:
            continue
        total = 1.7 * match
        prev = pos-1
        aligned = [(old,last)]
        for step, row in enumerate(reversed(query[max(0,len(query)-10):-1])):
            if prev < 0:
                break
            candidates = [(similar(row[2], parsed[j][2]) - .14*(prev-j), j)
                          for j in range(max(0,prev-2),prev+1)]
            sim, chosen = max(candidates)
            if sim < .52:
                continue
            total += sim * (.9**step)
            aligned.append((parsed[chosen][1], row[1]))
            prev = chosen-1
        owner_words = words(owner) | words(old_owner)
        if owner_words:
            total += 1.2 * len(words(owner) & words(old_owner)) / len(owner_words)
        total += .35*(path==file) + .12*(Path(path).parent==Path(file).parent)
        number = parsed[pos+1][0]
        # The local branch reads the supplied prefix exclusively, including the candidate block.
        block = "\n".join(lines[number:number+12]).strip()
        if not block or block.startswith(("class ", "def ", "async def ")):
            continue
        evidence = defaultdict(Counter)
        for a,b in aligned:
            if len(a) == len(b):
                for x,y in zip(a,b):
                    if x.isidentifier() and y.isidentifier():
                        evidence[x][y] += 1
        mapping = {x: next(iter(ys)) for x,ys in evidence.items() if len(ys)==1 and x not in ys}
        candidate = substitute(block, mapping)
        first = candidate.splitlines()[0]
        item = dict(text=candidate, score=round(total,4), matched=len(aligned), file=path, line=number)
        if first not in ranked or total > ranked[first]["score"]:
            ranked[first]=item
    return sorted(ranked.values(),key=lambda x:(-x["score"],x["file"],x["line"]))[:5]


def repository(job):
    repo, queries = job
    cache = {}
    index = defaultdict(list)
    with ZipFile(STAGE/"air_repoeval_official.zip") as z:
        for name in z.namelist():
            if not name.startswith(repo+"/") or not name.endswith(".py") or name.endswith("/config_batch_dict.py"):
                continue
            path = name.split("/",1)[1]
            text = z.read(name).decode("utf8",errors="replace")
            code = parse(text)
            cache[path] = (text.splitlines(), code)
            for pos, (_, _, key, owner) in enumerate(code[:-1]):
                tags = {("line",key), ("owner",owner,key[-1])}
                tags.update(("end",t,key[-1]) for t in key if t.isidentifier() and len(t)>2)
                for k in tags:
                    index[k].append((path,pos))
    return [dict(id=tid, choices=proposals(left,path,cache,index)) for tid,path,left in queries]


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("dev","confirm","full"))
    phase=parser.parse_args().phase
    ids=set(read("larger_panel_ids.json")["repoapi"].get(phase,[]))
    jobs=defaultdict(list)
    for row in dataset("repoapi"):
        m=row["metadata"]
        if phase=="full" or m["task_id"] in ids:
            jobs[m["repository"]].append((m["task_id"],m["file"],row["prompt"]))
    target=RESULTS/("air_sibling_"+phase+".jsonl")
    with ProcessPoolExecutor(3) as pool, target.with_suffix(".tmp").open("w",encoding="utf8") as f:
        for group in pool.map(repository,jobs.items()):
            for entry in group:
                f.write(json.dumps(entry)+"\n")
    target.with_suffix(".tmp").replace(target)
