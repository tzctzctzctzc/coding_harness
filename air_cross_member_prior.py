"""Paired CrossCodeEval test of a source-supported member prior."""
import argparse
from collections import defaultdict
import json
from statistics import mean

from air_compare import cluster_interval
from air_multimodel_table1 import OUTPUT, references, rows, write_json
from air_repo_layout_iteration import BACKBONES, QWEN_7B, weights
from air_selected_harness import cursor_kind
from air_table1 import RESULTS, UPSTREAM, read, scorer


RUN = RESULTS / 'air_cross_member_prior'


def candidate_paths(tokenizer, support):
    known = {r['name']: .85 for r in support['known'] if r['name'].isidentifier()}
    for example in support['choices']:
        name = example['name']
        if name not in known or not example['typed']:
            continue
        trusted = example['run'] >= 3 or (example['same'] and example['run'] >= 2)
        if trusted:
            known[name] = 2.25
        elif example['same']:
            known[name] = max(known[name], 1.25)
    named = sorted(known, key=lambda n: -known[n])[:48]
    packed = {}
    for name in named:
        for prefix in (name, ' '+name):
            ids = tuple(tokenizer.encode(prefix, add_special_tokens=False).ids)
            if 0 < len(ids) <= 7:
                packed[ids] = max(packed.get(ids, 0.), known[name])
    return [(list(ids), weight) for ids, weight in sorted(packed.items())]


def frozen(model):
    if model == QWEN_7B:
        replay = RESULTS/'air_method_trials/full_replay.jsonl.gz'
        put = {}
        for row in rows(replay):
            for tag, tid, arm, _, _ in row['assignments']:
                if tag == 'cceval' and arm == 'source_native':
                    put[tid] = row
        prior = {r['id']: r for r in rows(RESULTS/'air_method_trials/full_upstream/cceval_full.jsonl')
                 if r['arm'] == 'source_native'}
        for row in rows(RESULTS/'air_missing_fallback_predictions.jsonl'):
            prior[row['id']] = row
        return put, prior
    inputs = {r['id']: r['prompts']['harness'] for r in rows(OUTPUT/model/'cceval_inputs.jsonl.gz') if not r['fallback']}
    before = {r['id']: r for r in rows(OUTPUT/model/'predictions.jsonl') if r['tag']=='cceval' and r['arm']=='harness'}
    return inputs, before


def run(model, fraction):
    from tokenizers import Tokenizer
    from vllm import LLM, SamplingParams

    refs = references('cceval')
    inputs, control = frozen(model)
    assert len(refs) == 2665 and set(refs) == set(control) and len(inputs) == 2644
    assert all(control[i]['sha256']==p['sha256'] for i,p in inputs.items())
    evidence = {r['id']: r for r in rows(RESULTS/'air_member_calls_full.jsonl')}
    assert set(inputs) <= set(evidence)
    tok = Tokenizer.from_file(str(weights(model)/'tokenizer.json'))
    options = {i: candidate_paths(tok, evidence[i]) for i in inputs}
    options = {i: p for i,p in options.items() if p}
    assert all(cursor_kind(refs[i]['prompt']) == 'member' for i in options)
    metric = scorer(read('air_run_manifest.json')['author_sources']['evaluation.py'])
    folder = RUN/model
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'predictions.jsonl'
    output = {r['id']:r for r in rows(path)} if path.is_file() else {}
    engine = None

    def values(tid, text):
        target = refs[tid]['groundtruth']
        return (metric['compute_EM'](target,text),metric['compute_ES'](target,text),
                *metric['compute_identifier_match'](text,target))

    def stage(phase, ids):
        nonlocal engine
        active = [i for i in ids if i in options]
        pending = [i for i in active if i not in output]
        if pending and engine is None:
            engine = LLM(str(weights(model)), dtype='bfloat16', gpu_memory_utilization=fraction,
                         max_model_len=10000, max_num_seqs=64, disable_log_stats=True,
                         logits_processors=['air_member_prior:MemberPrior'])
        with path.open('a',encoding='utf8') as out:
            for pos in range(0,len(pending),128):
                batch = pending[pos:pos+128]
                params = [SamplingParams(temperature=0,max_tokens=48,extra_args={'member_paths':options[i]}) for i in batch]
                generated = engine.generate([inputs[i]['prompt'] for i in batch], params, use_tqdm=False)
                for tid, result in zip(batch, generated):
                    item = inputs[tid]
                    assert result.prompt_token_ids == item['prompt']['prompt_token_ids']
                    pred = result.outputs[0]
                    assert len(pred.token_ids) <= 48
                    row = dict(id=tid, repo=refs[tid]['metadata']['repository'], prompt_sha256=item['sha256'],
                               text=pred.text, input_tokens=item['input_tokens'], output_tokens=len(pred.token_ids))
                    output[tid] = row
                    out.write(json.dumps(row)+'\n')
                out.flush()
                print(model,phase,pos+len(batch),len(pending),'prompts',flush=True)
        paired = {i:(values(i,control[i]['text']),values(i,output.get(i,control[i])['text'])) for i in ids}
        groups = defaultdict(lambda:[0,0])
        wins = losses = 0
        for tid,(before,after) in paired.items():
            g = groups[refs[tid]['metadata']['repository']]
            g[0] += 1
            g[1] += after[0]-before[0]
            wins += after[0]>before[0]
            losses += after[0]<before[0]
        cols = [{k:100*mean(col) for k,col in zip(UPSTREAM,zip(*(pair[i] for pair in paired.values())))} for i in (0,1)]
        report = dict(n=len(ids),active=len(active),wins=wins,losses=losses,net=wins-losses,
                      gain_pp=100*(wins-losses)/len(ids),repo_ci95=cluster_interval(list(groups.values())),
                      control=cols[0],method=cols[1])
        write_json(folder/(phase+'.json'),report)
        print(model,phase,report,flush=True)
        return wins-losses

    panels = read('larger_panel_ids.json')['cceval']
    assert not {refs[i]['metadata']['repository'] for i in panels['dev']} & {refs[i]['metadata']['repository'] for i in panels['confirm']}
    if stage('development',panels['dev']) >= 6 and stage('confirmation',panels['confirm']) >= 3:
        stage('full',list(refs))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('model',choices=BACKBONES)
    cli.add_argument('--fraction',type=float,default=.36)
    a = cli.parse_args()
    run(a.model,a.fraction)
