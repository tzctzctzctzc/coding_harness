"""Stream one greedy decode and stop once a repository API statement closes."""
import argparse
import asyncio
from collections import defaultdict
from contextlib import aclosing
import json
from statistics import mean

from air_multimodel_table1 import OUTPUT, references, rows, write_json
from air_output_policy import CALL, DECL, variants
from air_repo_call_witness import RAW_RENDERER, predictions
from air_repo_layout_iteration import BACKBONES, definitions, packed, priors, weights
from air_repo_open_call_budget import complete_call, open_call
from air_table1 import RESULTS, UPSTREAM, read, scorer


async def run(model, fraction, full_table=False):
    from transformers import AutoTokenizer
    from vllm import AsyncEngineArgs, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM

    data = references('repoapi')
    known = definitions(data)
    metrics = scorer(read('air_run_manifest.json')['author_sources']['evaluation.py'])
    if model in RAW_RENDERER:
        baseline = predictions(model, 'air')
        inputs = {r['id']: r['prompts']['air'] for r in rows(OUTPUT/model/'repoapi_inputs.jsonl.gz')}
    else:
        baseline = priors(model)
        inputs = {i: p for i, _, p in packed(model)}
    assert set(baseline) == set(inputs) == set(data)
    visible_names = {i: set(DECL.findall(r['prompt'])) for i, r in data.items()}
    folder = RESULTS/'air_repo_streaming_budget'/model
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'predictions.jsonl'
    generated = {r['id']: r for r in rows(path)} if path.is_file() else {}
    location = str(weights(model))
    tok = AutoTokenizer.from_pretrained(location, local_files_only=True)
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(model=location, dtype='bfloat16', max_model_len=10000,
                                                     gpu_memory_utilization=fraction, max_num_seqs=64,
                                                     disable_log_stats=True))
    params = SamplingParams(temperature=0, max_tokens=96, output_kind=RequestOutputKind.CUMULATIVE)

    def extract(tid, text):
        ref = data[tid]
        m = ref['metadata']
        return variants(text, ref['prompt'], m['file'], known[m['repository']], '', None)['repo_call']

    def score(tid, text):
        target = data[tid]['groundtruth']
        code = extract(tid, text)
        return (metrics['compute_EM'](target, code), metrics['compute_ES'](target, code),
                *metrics['compute_identifier_match'](code, target))

    async def one(tid):
        entry = inputs[tid]
        assert entry['sha256'] == baseline[tid]['sha256']
        m = data[tid]['metadata']
        defs = known[m['repository']]
        accepted_extension = None
        checked_lines = 0
        stop = 'engine'
        async with aclosing(engine.generate(entry['prompt'], params, request_id=tid)) as stream:
            async for event in stream:
                assert len(event.prompt_token_ids) == entry['input_tokens'] <= 8000
                out = event.outputs[0]
                count = len(out.token_ids)
                text = out.text
                if accepted_extension is None and count >= 48:
                    at_boundary = text if count == 48 else tok.decode(out.token_ids[:48], skip_special_tokens=True)
                    accepted_extension = open_call(extract(tid, at_boundary))
                    if not accepted_extension:
                        text = at_boundary
                        stop = 'budget'
                        await engine.abort(tid)
                        break
                lines = text.count('\n')
                if lines > checked_lines:
                    checked_lines = lines
                    statement = complete_call(extract(tid, text), require_newline=True)
                    if statement and any(n in visible_names[tid] or defs.get(n, set())-{m['file']}
                                         for n in CALL.findall(statement)):
                        stop = 'closed_call'
                        await engine.abort(tid)
                        break
        return dict(id=tid, repo=m['repository'], prompt_sha256=entry['sha256'], text=text, emitted_tokens=count,
                    input_tokens=entry['input_tokens'], stop=stop, extended=bool(accepted_extension))

    async def stage(phase, ids):
        from air_compare import cluster_interval

        pending = [i for i in ids if i not in generated]
        with path.open('a', encoding='utf8') as stream:
            for pos in range(0, len(pending), 128):
                batch = pending[pos:pos+128]
                for row in await asyncio.gather(*(one(i) for i in batch)):
                    generated[row['id']] = row
                    stream.write(json.dumps(row)+'\n')
                stream.flush()
                print(model, phase, pos+len(batch), len(pending), 'streamed', flush=True)
        previous = {i: score(i, baseline[i]['text']) for i in ids}
        current = {i: score(i, generated[i]['text']) for i in ids}
        groups = defaultdict(lambda: [0, 0])
        for tid in ids:
            assert generated[tid]['prompt_sha256'] == baseline[tid]['sha256']
            c = groups[generated[tid]['repo']]
            c[0] += 1
            c[1] += current[tid][0]-previous[tid][0]
        prior_correct = sum(x[0] for x in previous.values())
        correct = sum(x[0] for x in current.values())
        report = dict(n=len(ids), correct=correct, previous=prior_correct, net=correct-prior_correct,
                      gain_pp=100*(correct-prior_correct)/len(ids), repo_ci95=cluster_interval(list(groups.values())),
                      baseline_mean_emitted=mean(baseline[i]['generated_tokens'] for i in ids),
                      mean_emitted=mean(generated[i]['emitted_tokens'] for i in ids),
                      extended=sum(generated[i]['extended'] for i in ids),
                      closed=sum(generated[i]['stop']=='closed_call' for i in ids),
                      baseline_metrics={k: 100*mean(v) for k, v in zip(UPSTREAM, zip(*previous.values()))},
                      metrics={k: 100*mean(v) for k, v in zip(UPSTREAM, zip(*current.values()))})
        write_json(folder/(phase+'.json'), report)
        print(model, phase, report, flush=True)
        return report

    try:
        panel = read('larger_panel_ids.json')['repoapi']['confirm']
        checked = await stage('confirmation', panel)
        if full_table or (checked['net'] >= 4 and checked['mean_emitted'] <= checked['baseline_mean_emitted']):
            await stage('full', list(data))
    finally:
        engine.shutdown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=BACKBONES)
    parser.add_argument('--fraction', type=float, default=.4)
    parser.add_argument('--full-table', action='store_true')
    args = parser.parse_args()
    asyncio.run(run(args.model, args.fraction, args.full_table))
