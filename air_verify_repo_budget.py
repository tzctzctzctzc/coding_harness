"""Independently score the longer-output RepoEval experiments from saved text."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from air_compare import cluster_interval
from air_multimodel_table1 import references, rows, write_json
from air_output_policy import official, variants
from air_repo_open_call_budget import open_call
from air_score import score
from air_table1 import UPSTREAM, read, scorer
from air_verify_multimodel_table1 import load_definitions


def verify(folder, saved_baseline, arm, mode):
    data = references('repoapi')
    known = load_definitions()
    panel = read('larger_panel_ids.json')['repoapi']
    strict = official()
    metric = scorer(read('air_run_manifest.json')['author_sources']['evaluation.py'])
    baseline = {r['id']: r for r in rows(saved_baseline) if r.get('tag', 'repoapi') == 'repoapi' and r['arm'] == arm}
    assert set(baseline) == set(data)
    generated = {}
    for r in rows(folder/'predictions.jsonl'):
        tid = r['id']
        assert tid not in generated and r['repo'] == baseline[tid]['repo']
        if mode == 'tail':
            assert r['sha256'] == baseline[tid]['sha256'] and 0 <= r['generated_tokens'] <= 96
            assert r['extends_same_prefix'] == r['text'].startswith(baseline[tid]['text'])
        else:
            assert r['prompt_sha256'] == baseline[tid]['sha256'] and 0 <= r['emitted_tokens'] <= 96
            assert r['input_tokens'] == baseline[tid]['input_tokens'] <= 8000
        generated[tid] = r

    def extract(tid, text):
        ref = data[tid]
        m = ref['metadata']
        return variants(text, ref['prompt'], m['file'], known[m['repository']], '', None)['repo_call']

    checked = {}
    for stage, ids in [('development', panel['dev']), ('confirmation', panel['confirm']), ('full', list(data))]:
        path = folder/(stage+'.json')
        if not path.is_file():
            continue
        expected = json.loads(path.read_text(encoding='utf8'))
        correct = old = strict_new = strict_old = 0
        groups = defaultdict(lambda: [0, 0])
        values = [[], []]
        selected = []
        for tid in ids:
            target = data[tid]['groundtruth']
            previous = extract(tid, baseline[tid]['text'])
            if mode == 'tail':
                if baseline[tid]['generated_tokens'] == 48 and open_call(previous):
                    candidate = generated[tid]
                    selected.append(candidate)
                    text = candidate['text'] if candidate['extends_same_prefix'] else baseline[tid]['text']
                else:
                    assert tid not in generated
                    text = baseline[tid]['text']
            else:
                text = generated[tid]['text']
            predicted = extract(tid, text)
            a, b = score(target, previous), score(target, predicted)
            old += a
            correct += b
            strict_old += strict(target, [previous], 1)
            strict_new += strict(target, [predicted], 1)
            group = groups[baseline[tid]['repo']]
            group[0] += 1
            group[1] += b-a
            for entries, exact, candidate in zip(values, (a, b), (previous, predicted)):
                entries.append((exact, metric['compute_ES'](target, candidate),
                                *metric['compute_identifier_match'](candidate, target)))
        assert len(ids) == expected['n'] and (old, correct) == (expected['previous'], expected['correct'])
        if mode == 'tail':
            assert len(selected) == expected['selected']
            assert sum(not item['extends_same_prefix'] for item in selected) == expected['prefix_mismatch']
        else:
            assert mean(generated[i]['emitted_tokens'] for i in ids) == expected['mean_emitted']
        columns = [{k: 100*mean(column) for k, column in zip(UPSTREAM, zip(*records))} for records in values]
        if mode == 'stream':
            for key, actual in zip(('baseline_metrics', 'metrics'), columns):
                assert all(abs(actual[k]-expected[key][k]) < 1e-8 for k in UPSTREAM)
        checked[stage] = dict(n=len(ids), control=old, method=correct, repo_ci95=cluster_interval(list(groups.values())),
                              control_metrics=columns[0], method_metrics=columns[1],
                              strict_repoeval_scoring=dict(control=strict_old, method=strict_new))
    assert checked
    return checked


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('folder', type=Path)
    cli.add_argument('baseline', type=Path)
    cli.add_argument('--arm', default='air')
    cli.add_argument('--mode', choices=('tail', 'stream'), default='tail')
    args = cli.parse_args()
    result = verify(args.folder, args.baseline, args.arm, args.mode)
    write_json(args.folder/'cpu_check.json', result)
    print(result)
