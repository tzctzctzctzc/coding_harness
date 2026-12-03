"""Replay a second prompt only after a draft conflicts with visible member evidence."""
import argparse
from statistics import mean

from air_cross_stop_replay import alternatives, paired, publisher_labels
from air_early_source import cross_outputs, model_tokenizer
from air_member_attribution import matched_rows, member
from air_multimodel_table1 import references, rows, write_json
from air_score import score
from air_table1 import RESULTS, read


def prompt_hash(record):
    return record.get('sha256', record.get('prompt_sha256'))


def run(publisher):
    refs = references('cceval')
    panel = read('larger_panel_ids.json')['cceval']
    dev_repos = {refs[i]['metadata']['repository'] for i in panel['dev']}
    phases = dict(full=list(refs), development=panel['dev'], confirmation=panel['confirm'],
                  outside_development=[i for i in refs if refs[i]['metadata']['repository'] not in dev_repos])
    names = {r['id']: {x['name'] for x in r['known']} for r in rows(RESULTS/'air_member_calls_full.jsonl')}
    assert set(names) <= set(refs)
    main = read('air_verified_main_table.json')['tables']
    table = {}
    for model, original in main.items():
        packed = {r['id']: r for r in rows(RESULTS/original['cross_selected_predictions']['path'])}
        source = cross_outputs(model)
        retrieved = matched_rows(model)
        tok = model_tokenizer(model)
        decisions = {}
        predictions = {}
        for i, first in packed.items():
            if first['auxiliary_hint']:
                primary = source[i]
                alt = retrieved.get(i, primary)
            else:
                primary = retrieved.get(i, source[i])
                alt = source[i]
            assert first['text'] == primary['text'] and first['prompt_sha256'] == prompt_hash(primary)
            current, _ = alternatives(tok, refs[i]['prompt'], first)
            known = names.get(i, set())
            needs_retry = bool(known) and member(first['text']) not in known
            assert member(first['text']) == member(current['first_physical_line'][0])
            requested = needs_retry and prompt_hash(alt) != first['prompt_sha256']
            accepted = False
            chosen_cuts = current
            cost = first['output_tokens']
            short_cost = current['first_physical_line'][1]
            if requested:
                alt_tokens = alt.get('generated_tokens', alt.get('output_tokens'))
                alt_cuts, _ = alternatives(tok, refs[i]['prompt'], dict(alt, output_tokens=alt_tokens))
                assert member(alt['text']) == member(alt_cuts['first_physical_line'][0])
                accepted = member(alt['text']) in known
                if accepted:
                    chosen_cuts = alt_cuts
                cost += alt_tokens
                short_cost += alt_cuts['first_physical_line'][1]
            predictions[i] = dict(fixed48=current['fixed48'], first_line=current['first_physical_line'],
                                  retry=(chosen_cuts['fixed48'][0], cost), retry_first_line=(chosen_cuts['first_physical_line'][0], short_cost))
            decisions[i] = requested, accepted
        assert set(predictions) == set(refs)
        if publisher:
            labels = publisher_labels(list(refs), predictions)
            expected = original['cross_selected_original_scorer_EM']
        else:
            labels = {i: {m: score(refs[i]['groundtruth'], text) for m, (text, _) in p.items()} for i, p in predictions.items()}
            expected = original['cross_selected']['EM']
        result = {}
        for phase, ids in phases.items():
            result[phase] = dict(n=len(ids), requested=sum(decisions[i][0] for i in ids),
                                 accepted=sum(decisions[i][1] for i in ids), metrics=paired(ids, refs, predictions, labels))
        assert abs(result['full']['metrics']['fixed48']['em'] - expected) < 1e-7
        table[model] = result
        print(model, 'requests', result['full']['requested'],
              [(m, round(x['em'], 2), round(x['mean_tokens'], 2)) for m, x in result['full']['metrics'].items()], flush=True)
    macro = {}
    for phase in phases:
        cells = [r[phase] for r in table.values()]
        macro[phase] = dict(request_rate=mean(c['requested']/c['n'] for c in cells),
                            metrics={m: {k: mean(c['metrics'][m][k] for c in cells) for k in ('em', 'mean_tokens', 'gain_pp')}
                                     for m in cells[0]['metrics']})
    label = 'publisher' if publisher else 'paper'
    write_json(RESULTS/f'air_cross_source_retry_{label}.json',
               dict(scope='Offline replay of two recorded greedy prompt alternatives. Truncated token counts are estimates.',
                    macro=macro, table=table))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--publisher', action='store_true')
    run(parser.parse_args().publisher)
