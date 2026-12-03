"""Recompute the paired CrossCodeEval scores without loading a model."""
import argparse
from pathlib import Path
from statistics import mean
import json

from air_multimodel_table1 import references, rows, write_json
from air_table1 import UPSTREAM, read, scorer


def verify(folder, baseline, arm, fallback):
    refs = references('cceval')
    previous = {r['id']:r for r in rows(baseline) if r.get('tag','cceval')=='cceval' and r['arm']==arm}
    if fallback:
        previous.update({r['id']:r for r in rows(fallback)})
    assert set(previous)==set(refs)
    revisions = {}
    for row in rows(folder/'predictions.jsonl'):
        i = row['id']
        assert i not in revisions and previous[i]['sha256']==row['prompt_sha256']
        assert previous[i]['repo']==row['repo']==refs[i]['metadata']['repository']
        assert 0<=row['output_tokens']<=48 and 0<row['input_tokens']<=8000
        revisions[i]=row
    metric = scorer(read('air_run_manifest.json')['author_sources']['evaluation.py'])
    panel = read('larger_panel_ids.json')['cceval']
    checked = {}

    def values(i,row):
        text = row['text']
        goal = refs[i]['groundtruth']
        return (metric['compute_EM'](goal,text),metric['compute_ES'](goal,text),*metric['compute_identifier_match'](text,goal))

    for phase, ids in (('development',panel['dev']),('confirmation',panel['confirm']),('full',list(refs))):
        f=folder/(phase+'.json')
        if not f.is_file():
            continue
        result=json.loads(f.read_text(encoding='utf8'))
        base=[values(i,previous[i]) for i in ids]
        method=[values(i,revisions.get(i,previous[i])) for i in ids]
        assert result['n']==len(ids) and result['active']==sum(i in revisions for i in ids)
        assert result['net']==sum(b[0]-a[0] for a,b in zip(base,method))
        checked[phase]={'n':len(ids),'net':result['net']}
        for key,col in (('control',base),('method',method)):
            values_pct={k:100*mean(v) for k,v in zip(UPSTREAM,zip(*col))}
            assert all(abs(values_pct[k]-result[key][k])<1e-8 for k in UPSTREAM)
            checked[phase][key]=values_pct
    assert checked
    return checked


if __name__ == '__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('folder',type=Path)
    cli.add_argument('baseline',type=Path)
    cli.add_argument('--arm',default='harness')
    cli.add_argument('--fallback',type=Path)
    args=cli.parse_args()
    result=verify(args.folder,args.baseline,args.arm,args.fallback)
    write_json(args.folder/'cpu_check.json',result)
    print(result)
