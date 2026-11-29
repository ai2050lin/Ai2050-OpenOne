"""Independently verify source token values, exact word groups and analytical eligibility."""
import json,struct
from pathlib import Path
from collections import defaultdict
import numpy as np
from colon_reference_conflict import D,SOURCE,CONT,COLORS,ROOT,read,rows,save,file_sha
from b29_cache_review import PAGE
ARMS=('native','noun','rotated','restore')
def review():
    qq=rows(D/'questions.jsonl');ms=rows(D/'materials.jsonl');rs=rows(D/'case_results.jsonl')
    assert file_sha(D/'materials.jsonl')==read(D/'material-seal.json')['sha']
    assert [r['case_id'] for r in rs]==[q['case_id'] for q in qq]==[q['case_id'] for q in ms]
    con=read(D/'conclusion.json');choices=con['choices'];ids=sum(choices,[])
    assert len(ids)==len(set(ids))
    points=np.zeros((len(rs),len(ARMS),len(ids)),np.uint16);present=np.zeros((len(rs),len(ARMS)),bool)
    parts=defaultdict(list)
    for i,r in enumerate(rs):
        assert all(r[k]==v for k,v in ms[i].items())
        assert r['admitted']==bool(r['A'] and r['R'] and r['A']!=r['R'] and r['identity'])
        parts[r['fields']].append((i,r))
    err=0
    for name,rr in parts.items():
        with np.load(SOURCE/name) as z:
            sid=z['ids'];fields={a:z[a] for a in ARMS if any(a in r['readouts'] for i,r in rr)}
        for i,r in rr:
            j=r['parent_row'];assert sid[j]==r['case_id']
            for a,u in r['readouts'].items():
                ai=ARMS.index(a);present[i,ai]=True
                v=fields[a][j,ids].copy()
                if ai:v^=fields['native'][j,ids]
                points[i,ai]=v
                decoded=[struct.unpack('>f',struct.pack('>I',int(b)<<16))[0] for b in v]
                assert decoded==sum(u['values'],[])
                groups=[float(np.logaddexp.reduce(t)) for t in u['values']]
                err=max(err,max(abs(x-y) for x,y in zip(groups,u['group_logits'])))
                if r['admitted']:
                    margin=groups[COLORS.index(r['A'])]-groups[COLORS.index(r['R'])]
                    err=max(err,abs(margin-r['margins'][a]))
            if r['admitted']:assert np.array_equal(points[i,0],points[i,3])
    assert err<1e-10
    np.savez_compressed(D/'word-values.npz',case_ids=[r['case_id'] for r in rs],arms=ARMS,word_ids=ids,raw_bf16=points,present=present)
    with np.load(D/'word-values.npz') as zz:assert np.array_equal(points,zz['raw_bf16']) and np.array_equal(present,zz['present'])
    state=con['counts']['all'];assert state['admitted']==sum(bool(r['admitted']) for r in rs)
    save(D/'validation.json',dict(questions=len(qq),word_forms=len(ids),recomputed_words=int(present.sum())*len(ids),readouts=int(present.sum()),
        max_group_error=err,raw_hash=file_sha(D/'word-values.npz'),parent_vocab_shards=len(parts),material_hash=file_sha(D/'materials.jsonl')))
    selected=[r['case_id'] for r in rs if r['R']];selected+= [next(r['case_id'] for r in rs if not r['native'] and not r['human'])]
    save(D/'view-check.json',dict(page=PAGE,samples=selected))
    save(D/'lookup.json',[dict(id=r['case_id'],name=r['noun'],aliases=[r['sense']],measured=True) for r in rs])
    libs=ROOT/'frontend/node_modules';plot=libs/'plotly.js/dist/plotly-gl3d.min.js'
    tpl=Path(__file__).with_name('colon_reference_view.html').read_text('utf8')
    db=dict(rows=rs,choices=choices,colours=COLORS)
    tpl=tpl.replace('/*PLOT*/',plot.read_text('utf8')).replace('__DATA__',json.dumps(db,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c'))
    tpl+='<template>'+plot.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>'
    (D/PAGE).write_text(tpl,'utf8');print(read(D/'validation.json'))
if __name__=='__main__':review()
