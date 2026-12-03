"""Measure the separate longer-output protocol on calls still open at 48 tokens."""
import argparse
import ast
from collections import defaultdict
from io import StringIO
import json
import tokenize

import air_repo_layout_iteration as repo
from air_multimodel_table1 import OUTPUT, references, rows, write_json
from air_output_policy import variants
from air_repo_call_witness import RAW_RENDERER, predictions
from air_score import score
from air_table1 import RESULTS, read


def open_call(text):
    stack = []
    pairs = {')': '(', ']': '[', '}': '{'}
    try:
        for token in tokenize.generate_tokens(StringIO(text.lstrip()).readline):
            if token.type == tokenize.NEWLINE:
                return False
            if token.type != tokenize.OP:
                continue
            if token.string in '([{':
                stack.append(token.string)
            elif token.string in pairs:
                if not stack or stack.pop() != pairs[token.string]:
                    return False
    except (tokenize.TokenError, IndentationError):
        pass
    return '(' in stack


def complete_call(text, require_newline=False):
    """First complete Python statement, if that statement contains a call."""
    text = text.lstrip()
    try:
        for token in tokenize.generate_tokens(StringIO(text).readline):
            if token.type == tokenize.NEWLINE:
                if require_newline and not token.string:
                    return ''
                statement = ''.join(text.splitlines(keepends=True)[:token.start[0]])
                tree = ast.parse(statement)
                if len(tree.body) == 1 and any(isinstance(node, ast.Call) for node in ast.walk(tree)):
                    return statement
                return ''
    except (tokenize.TokenError, SyntaxError):
        pass
    return ''


def study(model, fraction):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    data = references('repoapi')
    known = repo.definitions(data)

    def extracted(i, text):
        r = data[i]
        m = r['metadata']
        return variants(text, r['prompt'], m['file'], known[m['repository']], '', None)['repo_call']

    if model in RAW_RENDERER:
        baseline = predictions(model, 'air')
        inputs = {r['id']: r['prompts']['air'] for r in rows(OUTPUT/model/'repoapi_inputs.jsonl.gz')}
    else:
        baseline = repo.priors(model)
        inputs = {i: p for i, _, p in repo.packed(model)}
    assert set(baseline) == set(inputs) == set(data)
    eligible = {i for i, r in baseline.items() if r['generated_tokens'] == 48 and open_call(extracted(i, r['text']))}
    folder = RESULTS/'air_repo_open_call_budget'/model
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'predictions.jsonl'
    generated = {r['id']: r for r in rows(path)} if path.is_file() else {}
    tokenizer = AutoTokenizer.from_pretrained(str(repo.weights(model)), local_files_only=True)
    engine = None
    settings = SamplingParams(temperature=0, max_tokens=96)

    def stage(name, ids):
        nonlocal engine
        selected = [i for i in ids if i in eligible]
        pending = [i for i in selected if i not in generated]
        if pending and engine is None:
            engine = LLM(str(repo.weights(model)), dtype='bfloat16', max_model_len=10000,
                         gpu_memory_utilization=fraction, max_num_seqs=64, disable_log_stats=True)
        with path.open('a', encoding='utf8') as stream:
            for pos in range(0, len(pending), 128):
                batch = pending[pos:pos+128]
                outputs = engine.generate([inputs[i]['prompt'] for i in batch], settings, use_tqdm=False)
                for i, output in zip(batch, outputs):
                    entry = inputs[i]
                    assert baseline[i]['sha256'] == entry['sha256']
                    assert len(output.prompt_token_ids) == entry['input_tokens'] <= 8000
                    sample = output.outputs[0]
                    matches = sample.text.startswith(baseline[i]['text'])
                    row = dict(id=i, repo=baseline[i]['repo'], sha256=entry['sha256'], text=sample.text,
                               generated_tokens=len(sample.token_ids), extends_same_prefix=matches)
                    generated[i] = row
                    stream.write(json.dumps(row)+'\n')
                stream.flush()
                print(name, pos+len(batch), len(pending), 'completed calls', flush=True)
        results = defaultdict(lambda: [0, 0, 0])
        wins = losses = stopped_correct = baseline_tokens = replay_tokens = 0
        for i in ids:
            item = baseline[i]
            r = generated.get(i) if i in eligible else None
            actual = r['text'] if r and r['extends_same_prefix'] else item['text']
            target = data[i]['groundtruth']
            completion = extracted(i, actual)
            old = score(target, extracted(i, item['text']))
            new = score(target, completion)
            statement = complete_call(completion)
            saved = 0
            emitted = r['generated_tokens'] if r and r['extends_same_prefix'] else item['generated_tokens']
            if statement and len(statement) < len(completion.lstrip()):
                offset = actual.find(completion.lstrip())
                if offset >= 0:
                    kept = len(tokenizer.encode(actual[:offset]+statement, add_special_tokens=False))
                    saved = max(0, emitted-kept)
            stopped_correct += score(target, statement if saved else completion)
            baseline_tokens += item['generated_tokens']
            replay_tokens += emitted-saved
            results[item['repo']][0] += 1
            results[item['repo']][1] += old
            results[item['repo']][2] += new
            wins += new > old
            losses += new < old
        count = sum(v[1] for v in results.values())
        improved = sum(v[2] for v in results.values())
        extra = sum(max(0, generated[i]['generated_tokens']-48) for i in selected)
        report = dict(n=len(ids), selected=len(selected), prefix_mismatch=sum(not generated[i]['extends_same_prefix'] for i in selected),
                      previous=count, correct=improved, net=improved-count, gain_pp=100*(improved-count)/len(ids),
                      wins=wins, losses=losses, extra_decoded_tokens=extra,
                      simulated_mean_increment_tokens=extra/len(ids), by_repo=results,
                      offline_statement_stopping=dict(correct=stopped_correct,
                          baseline_mean_decoded_tokens=baseline_tokens/len(ids),
                          replay_mean_decoded_tokens=replay_tokens/len(ids)))
        write_json(folder/(name+'.json'), report)
        print(model, name, report, flush=True)
        return improved-count

    panel = read('larger_panel_ids.json')['repoapi']
    assert not {baseline[i]['repo'] for i in panel['dev']} & {baseline[i]['repo'] for i in panel['confirm']}
    if stage('development', panel['dev']) >= 6 and stage('confirmation', panel['confirm']) >= 3:
        stage('full', list(data))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('model', choices=repo.BACKBONES)
    cli.add_argument('--fraction', type=float, default=.41)
    args = cli.parse_args()
    study(args.model, args.fraction)
