"""Assemble one two-benchmark table from verified full-set predictions."""
import argparse
from pathlib import Path
from statistics import mean

from air_multimodel_table1 import EXPECTED, references, write_json
from air_selected_harness import cursor_kind
from air_table1 import RESULTS, UPSTREAM, read
from air_weights import digest


def assemble(use_prior):
    frozen = RESULTS/'air_table1_v1.json'
    old = read(frozen.name)
    assert digest(frozen) == '1292d5dc23309dc1b0ee2a24600d68fb3d343aa11ee75d6c1780703686113519'
    routes = {}
    for tag, expected in (('cceval','member'),('repoapi','next_statement')):
        data = references(tag)
        assert len(data) == EXPECTED[tag]
        assert {cursor_kind(row['prompt']) for row in data.values()} == {expected}
        routes[expected] = tag

    matched = read('air_table1_cursor_control.json')
    assert matched['scorer_sha256']==read('air_run_manifest.json')['author_sources']['evaluation.py']
    native_controls = {'Qwen2.5-Coder-7B': {
        'phase':'full', 'n':matched['paired']['full']['n'], 'gain_pp':matched['paired']['full']['gain_pp'],
        'repo_ci95':matched['paired']['full']['repo_ci95'], 'control':matched['metrics_pct']['native_air'],
        'source_harness':matched['metrics_pct']['source_native'], 'result_source':'air_table1_cursor_control.json'}}
    unified = {}
    for model, before in old['table'].items():
        cross = before['cceval']
        cross_method = cross['metrics'][cross['method']]
        cross_source = frozen.name
        if use_prior:
            path = Path('air_cross_member_prior')/model
            member = read(path/'full.json')
            check = read(path/'cpu_check.json')['full']
            assert member['n']==check['n']==EXPECTED['cceval']
            assert member['method']==check['method'] and member['net']>0
            cross_method = check['method']
            cross_source = str(path/'full.json')

        directory = Path('air_cross_matched_backbones')/model
        verified = RESULTS/directory/'cpu_check.json'
        if verified.is_file():
            check = read(directory/'cpu_check.json')
            phase = 'full' if 'full' in check else 'confirmation'
            report = read(directory/(phase+'.json'))
            assert report['n']==check[phase]['n'] and report['gain_pp']==check[phase]['gain_pp']
            native_controls[model] = {'phase':phase, **report,'result_source':str(directory/(phase+'.json'))}

        path = Path('air_repo_streaming_budget')/model
        repo = read(path/'full.json')
        quality = read(path/'cpu_check.json')['full']
        assert repo['n']==quality['n']==EXPECTED['repoapi']
        assert (repo['correct'], repo['previous'])==(quality['method'], quality['control'])
        assert quality['method_metrics']==repo['metrics'] and quality['control_metrics']==repo['baseline_metrics']
        unified[model] = {
            'cceval': {'n': EXPECTED['cceval'], 'published_reference': cross['published'], 'method': cross_method,
                       'gain_to_published': {k:cross_method[k]-cross['published'][k] for k in UPSTREAM},
                       'result_source':cross_source},
            'repoapi': {'n': EXPECTED['repoapi'], 'published_reference': before['repoapi']['published'],
                        'same_prompt_fixed_48':quality['control_metrics'], 'method':quality['method_metrics'],
                        'gain_to_same_prompt_fixed_48':{k:quality['method_metrics'][k]-quality['control_metrics'][k] for k in UPSTREAM},
                        'strict_repoeval_scoring':quality['strict_repoeval_scoring'], 'repo_ci95_em_gain':quality['repo_ci95'],
                        'mean_emitted_tokens':repo['mean_emitted'], 'fixed_mean_emitted_tokens':repo['baseline_mean_emitted'],
                        'prediction_sha256':digest(RESULTS/path/'predictions.jsonl'), 'result_source':str(path/'full.json')}
        }
    summary = {
        'crosscodeeval_mean_em_gain_to_published':mean(row['cceval']['gain_to_published']['EM'] for row in unified.values()),
        'repoeval_mean_em_gain_to_same_prompt_fixed_48':mean(row['repoapi']['gain_to_same_prompt_fixed_48']['EM'] for row in unified.values()),
        'repoeval_mean_emitted_tokens':mean(row['repoapi']['mean_emitted_tokens'] for row in unified.values()),
        'repoeval_fixed_mean_emitted_tokens':mean(row['repoapi']['fixed_mean_emitted_tokens'] for row in unified.values())
    }
    return {'routes_verified_from_visible_cursor':routes,'input_token_limit':8000, 'decodes':1,
            'shared_crosscodeeval_fallback':21,
            'member':{'max_output_tokens':48,'source_context':True,'member_prior':use_prior},
            'next_statement':{'initial_token_limit':48,'open_call_token_limit':96,'early_stop_at_closed_call':True},
            'scorer_sha256':read('air_run_manifest.json')['author_sources']['evaluation.py'],
            'frozen_table_sha256':digest(frozen),'summary':summary,'table':unified,
            'crosscodeeval_same_budget_and_cursor_controls':native_controls}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--member-prior',action='store_true')
    args = parser.parse_args()
    result = assemble(args.member_prior)
    write_json(RESULTS/'air_unified_table.json',result)
    for model,row in result['table'].items():
        print(model, round(row['cceval']['method']['EM'],4), round(row['repoapi']['method']['EM'],4),
              round(row['repoapi']['mean_emitted_tokens'],4))
