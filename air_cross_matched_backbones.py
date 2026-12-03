"""Compare source evidence with the same native FIM cursor and token count."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
import pickle
from statistics import mean

from air_compare import cluster_interval
from air_multimodel_inputs import candidate
from air_multimodel_table1 import FIM, MODEL_ROOT, OUTPUT, assignment, references, rows, write_json
from air_table1 import RESULTS, ROOT, UPSTREAM, read, scorer


RUN = RESULTS/'air_cross_matched_backbones'


def controls(model, ids, data, tok):
    if model == 'Qwen2.5-Coder-3B':
        from utils_transformer import get_tokenizer

        qwen7 = get_tokenizer(str(ROOT/'assets/Qwen2.5-Coder-7B'))
        assert json.loads(qwen7.backend_tokenizer.to_str()) == json.loads(tok.backend_tokenizer.to_str())
        assert qwen7.special_tokens_map == tok.special_tokens_map
        found = {}
        for row in rows(RESULTS/'air_replay_full.jsonl.gz'):
            for tag, tid, arm, _, _ in row['assignments']:
                if tag=='cceval' and arm=='native_air' and tid in ids:
                    assert tid not in found and not row['regex']
                    found[tid] = assignment(row['prompt'],row['input_tokens'])
        return found

    @lru_cache(maxsize=1)
    def chunks(repo):
        path = ROOT/'cache'/'slices'/(model+'-slice_size800')/(repo+'.pkl')
        with path.open('rb') as stream:
            return {r['id']:r for r in pickle.load(stream)}

    result = {}
    for row in rows(OUTPUT/model/'cceval_inputs.jsonl.gz'):
        tid = row['id']
        if tid not in ids or row['fallback']:
            continue
        pool = chunks(row['repo'])
        ranked = [pool[i] for i in row['ranked_chunks']]
        result[tid] = candidate('cceval',model,tok,data[tid],row['prompts']['air']['prompt'],ranked,{},[], '')
    return result


def run(model, phase, fraction):
    from utils_transformer import get_tokenizer
    from vllm import LLM, SamplingParams

    data = references('cceval')
    ids = read('larger_panel_ids.json')['cceval']['confirm'] if phase=='confirmation' else list(data)
    assert len(ids)==(256 if phase=='confirmation' else 2665)
    keep = set(ids)
    old_inputs = {r['id']:r for r in rows(OUTPUT/model/'cceval_inputs.jsonl.gz') if r['id'] in keep}
    old = {r['id']:r for r in rows(OUTPUT/model/'predictions.jsonl')
           if r['tag']=='cceval' and r['arm']=='harness' and r['id'] in keep}
    assert set(old)==set(old_inputs)==keep
    tok = get_tokenizer(str(MODEL_ROOT/model))
    prompts = controls(model,keep,data,tok)
    shared = {i for i,r in old_inputs.items() if r['fallback']}
    assert set(prompts)==keep-shared
    fim = tok.convert_tokens_to_ids(FIM[model][0])
    for i,p in prompts.items():
        a = p['prompt']['prompt_token_ids']
        orig = old_inputs[i]['prompts']['harness']
        b = orig['prompt']['prompt_token_ids']
        assert len(a)==len(b)==p['input_tokens']==old[i]['input_tokens']
        assert old[i]['sha256']==orig['sha256']
        assert a[len(a)-1-a[::-1].index(fim):]==b[len(b)-1-b[::-1].index(fim):]

    folder = RUN/model
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/'predictions.jsonl'
    cached = {r['id']:r for r in rows(path)} if path.is_file() else {}
    pending = [i for i in ids if i in prompts and i not in cached and prompts[i]['sha256']!=old[i]['sha256']]
    if pending:
        engine = LLM(str(MODEL_ROOT/model),dtype='bfloat16',max_model_len=10000,
                     gpu_memory_utilization=fraction,max_num_seqs=64,disable_log_stats=True)
        params = SamplingParams(temperature=0,max_tokens=48)
        with path.open('a',encoding='utf8') as out:
            for pos in range(0,len(pending),128):
                batch = pending[pos:pos+128]
                scores = engine.generate([prompts[i]['prompt'] for i in batch],params,use_tqdm=False)
                for i,r in zip(batch,scores):
                    assert r.prompt_token_ids==prompts[i]['prompt']['prompt_token_ids']
                    result = r.outputs[0]
                    saved = dict(id=i,repo=old[i]['repo'],text=result.text,input_tokens=len(r.prompt_token_ids),
                                 output_tokens=len(result.token_ids),prompt_sha256=prompts[i]['sha256'],
                                 paired_source_sha256=old[i]['sha256'])
                    assert saved['output_tokens']<=48
                    cached[i]=saved
                    out.write(json.dumps(saved)+'\n')
                out.flush()
                print(model,phase,pos+len(batch),len(pending),'controls',flush=True)

    metric = scorer(read('air_run_manifest.json')['author_sources']['evaluation.py'])
    columns = [[],[]]
    project = defaultdict(lambda:[0,0])
    wins = losses = 0
    for i in ids:
        if i in cached:
            assert cached[i]['prompt_sha256']==prompts[i]['sha256']
            assert cached[i]['paired_source_sha256']==old[i]['sha256']
        match = cached.get(i,old[i])
        goal=data[i]['groundtruth']
        values=[(metric['compute_EM'](goal,r['text']), metric['compute_ES'](goal,r['text']),
                 *metric['compute_identifier_match'](r['text'],goal)) for r in (match,old[i])]
        for out,m in zip(columns,values):
            out.append(m)
        diff=values[1][0]-values[0][0]
        group=project[old[i]['repo']]
        group[0]+=1
        group[1]+=diff
        wins+=diff>0
        losses+=diff<0
    before,after = [{k:100*mean(v) for k,v in zip(UPSTREAM,zip(*c))} for c in columns]
    report=dict(n=len(ids),control=before,source_harness=after,gain_pp=100*(wins-losses)/len(ids),
                wins=wins,losses=losses,repo_ci95=cluster_interval(list(project.values())),
                matched_prompt_token_counts=len(prompts),matched_cursor_token_sequences=len(prompts),shared_fallback=len(shared))
    write_json(folder/(phase+'.json'),report)
    print(model,phase,report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=tuple(FIM))
    p.add_argument('--phase',choices=('confirmation','full'),default='confirmation')
    p.add_argument('--fraction',type=float,default=.38)
    a=p.parse_args()
    run(a.model,a.phase,a.fraction)
