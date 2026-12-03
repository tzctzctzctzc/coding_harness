"""Verify the extra equal-length CrossCodeEval controls with the pinned scorer."""
import argparse
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from air_multimodel_table1 import references, rows, write_json
from air_table1 import RESULTS, UPSTREAM, read, scorer


def verify(folder, baseline=None):
    data = references('cceval')
    panel = read('larger_panel_ids.json')['cceval']['confirm']
    if baseline is None:
        key=f"results/air_multimodel_table1/{folder.name}/predictions.jsonl"
        with ZipFile(RESULTS/"air_table1_v1_evidence.zip") as z,z.open(key) as stream:
            method={r["id"]:r for r in map(json.loads,stream) if r["tag"]=="cceval" and r["arm"]=="harness"}
    else:
        method = {r['id']:r for r in rows(baseline) if r['tag']=='cceval' and r['arm']=='harness'}
    assert set(method)==set(data)
    paired={}
    for row in rows(folder/'predictions.jsonl'):
        i=row['id']
        assert i not in paired and row['paired_source_sha256']==method[i]['sha256']
        assert row['repo']==method[i]['repo']==data[i]['metadata']['repository']
        assert 0<row['input_tokens']==method[i]['input_tokens']<=8000 and 0<=row['output_tokens']<=48
        paired[i]=row
    metric = scorer(read('air_run_manifest.json')['author_sources']['evaluation.py'])
    checked={}
    for stage,ids in (('confirmation',panel),('full',list(data))):
        path=folder/(stage+'.json')
        if not path.is_file():
            continue
        report=json.loads(path.read_text(encoding='utf8'))
        cols=[[],[]]
        wins=losses=0
        for i in ids:
            target=data[i]['groundtruth']
            pair=[]
            for row in (paired.get(i,method[i]),method[i]):
                text=row['text']
                pair.append((metric['compute_EM'](target,text),metric['compute_ES'](target,text),
                             *metric['compute_identifier_match'](text,target)))
            for col, value in zip(cols,pair):
                col.append(value)
            wins+=pair[1][0]>pair[0][0]
            losses+=pair[1][0]<pair[0][0]
        assert report['n']==len(ids) and report['wins']==wins and report['losses']==losses
        assert abs(report['gain_pp']-100*(wins-losses)/len(ids))<1e-8
        for key,col in zip(('control','source_harness'),cols):
            assert all(abs(100*mean(v)-report[key][k])<1e-8 for k,v in zip(UPSTREAM,zip(*col)))
        checked[stage]={'n':len(ids),'wins':wins,'losses':losses,'gain_pp':report['gain_pp']}
    assert checked
    return checked


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('baseline',type=Path,nargs='?')
    a=p.parse_args()
    result=verify(a.folder,a.baseline)
    write_json(a.folder/'cpu_check.json',result)
    print(result)
