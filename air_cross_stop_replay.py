"""Replay stopping rules on recorded CrossCodeEval generations under an unchanged prompt."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from statistics import mean
import tokenize

from air_compare import cluster_interval
from air_early_source import model_tokenizer
from air_multimodel_table1 import references, rows, write_json
from air_score import score
from air_table1 import RESULTS, read


def physical_boundary(draft):
    offset = 0
    for line in draft.splitlines(keepends=True):
        offset += len(line)
        if line.endswith('\n') and line.strip():
            return offset
    return len(draft)


def logical_boundary(left, draft):
    current = left.rsplit('\n', 1)[-1].lstrip()
    offset = 0
    starts = [0]
    for line in (current + draft).splitlines(keepends=True):
        offset += len(line)
        starts.append(offset)
    try:
        for item in tokenize.generate_tokens(StringIO(current + draft).readline):
            if item.type == tokenize.NEWLINE and item.string:
                row, col = item.end
                return starts[row - 1] + col - len(current)
    except (tokenize.TokenError, SyntaxError):
        pass
    return len(draft)


def alternatives(tok, left, record):
    draft = record['text']
    recorded = record['output_tokens']
    offsets = tok.encode(draft, add_special_tokens=False).offsets
    cuts = {'fixed48': (draft, recorded)}
    for cap in (12, 16, 24, 32):
        if len(offsets) <= cap or recorded <= cap:
            cuts[f'fixed{cap}'] = draft, min(recorded, cap)
        else:
            cuts[f'fixed{cap}'] = draft[:offsets[cap - 1][1]], cap
    for name, boundary in (('first_physical_line', physical_boundary(draft)),
                           ('first_logical_line', logical_boundary(left, draft))):
        token_estimate = next((i for i, (_, end) in enumerate(offsets, 1) if end >= boundary), recorded)
        cuts[name] = draft[:boundary], min(recorded, token_estimate) if boundary < len(draft) else recorded
    return cuts, len(offsets) == recorded


def paired(ids, refs, guesses, labels):
    result = {}
    for mode in guesses[ids[0]]:
        repos = defaultdict(lambda: [0, 0])
        wins = losses = correct = 0
        for i in ids:
            got = labels[i][mode]
            delta = got - labels[i]['fixed48']
            group = repos[refs[i]['metadata']['repository']]
            group[0] += 1
            group[1] += delta
            correct += got
            wins += delta > 0
            losses += delta < 0
        result[mode] = dict(em=100 * correct / len(ids), correct=correct, wins=wins, losses=losses,
                            gain_pp=100 * (wins - losses) / len(ids),
                            paired_repo_ci95=cluster_interval(list(repos.values())),
                            mean_tokens=mean(guesses[i][mode][1] for i in ids))
    return result


def publisher_labels(ids, guesses):
    from air_publisher_cross_table import process_batch

    labels = {i: {} for i in ids}
    work = []
    for i in ids:
        baseline = guesses[i]['fixed48'][0]
        for name, (text, _) in guesses[i].items():
            if name != 'fixed48' and text != baseline:
                work.append((i, name, baseline, text))
    batches = [work[j:j+512] for j in range(0, len(work), 512)]

    def check(batch):
        return process_batch([(i, original, cut) for i, _, original, cut in batch], newline_only=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        for batch, scored in zip(batches, pool.map(check, batches)):
            for (i, name, _, _), (returned, before, after) in zip(batch, scored):
                assert returned == i
                assert labels[i].setdefault('fixed48', before) == before
                labels[i][name] = after
    missing = [(i, guesses[i]['fixed48'][0], '') for i in ids if 'fixed48' not in labels[i]]
    for i, value, _ in process_batch(missing, newline_only=True) if missing else ():
        labels[i]['fixed48'] = value
    for i in ids:
        for mode in guesses[i]:
            labels[i].setdefault(mode, labels[i]['fixed48'])
    return labels


def run(publisher):
    refs = references('cceval')
    panel = read('larger_panel_ids.json')['cceval']
    development = {refs[i]['metadata']['repository'] for i in panel['dev']}
    other = [i for i, r in refs.items() if r['metadata']['repository'] not in development]
    report = dict(scope='Offline replay of fixed-48 completions. Early token counts are estimates from re-encoded text.')
    table = report['table'] = {}
    main = read('air_verified_main_table.json')['tables']
    for model, original in main.items():
        tok = model_tokenizer(model)
        archive = RESULTS / original['cross_selected_predictions']['path']
        saved = {r['id']: r for r in rows(archive)}
        assert set(saved) == set(refs) and len(saved) == 2665
        guesses = {}
        consistent = 0
        for i, ref in refs.items():
            guesses[i], match = alternatives(tok, ref['prompt'], saved[i])
            consistent += match
        if publisher:
            labels = publisher_labels(list(refs), guesses)
            expected = original['cross_selected_original_scorer_EM']
        else:
            labels = {i: {m: score(refs[i]['groundtruth'], text) for m, (text, _) in a.items()} for i, a in guesses.items()}
            expected = original['cross_selected']['EM']
        summary = paired(list(refs), refs, guesses, labels)
        assert abs(summary['fixed48']['em'] - expected) < 1e-7
        table[model] = dict(n=len(refs), outside_development_n=len(other), reencoded_count_matches=consistent,
                            full=summary, outside_development_repositories=paired(other, refs, guesses, labels))
        print(model, [(m, round(x['em'], 2), round(x['mean_tokens'], 2)) for m, x in summary.items()], flush=True)
    write_json(RESULTS / ('air_cross_stop_publisher.json' if publisher else 'air_cross_stop_paper.json'), report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--publisher', action='store_true')
    run(parser.parse_args().publisher)
