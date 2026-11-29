"""Read the saved full vocabulary independently, audit the forecasts and build the per-question replay."""
import json
from pathlib import Path
import numpy as np
from fine_colour_history import D, PARENT, ROOT, file_sha, read, save
from unaided_colour_memory import COLORS, lines
from b29_cache_review import PAGE

def review():
    rows = lines(D/'case_results.jsonl')
    lex = read(D/'lexicon.json')
    conclusion = read(D/'conclusion.json')
    cap = read(D/'capture.json')
    parents = {r['case_id']:r for r in lines(PARENT/'case_results.jsonl')}
    by_id = {r['case_id']:r for r in rows}
    choice = read(PARENT/'protocol.json')['analysis']['selection']['choices']
    fine = [w['id'] for w in lex['words']]
    raw_basic = [lex['basic'][c] for c in COLORS]
    verified = set()
    errors = []
    for name, sha in cap['files'].items():
        assert file_sha(D/name)==sha
        with np.load(D/name) as matrix:
            for i, key in enumerate(matrix['ids'].tolist()):
                row = by_id[key]
                parent = parents[key]
                bits = matrix['bf16'][i]
                assert bits.shape==(cap['vocab'],)
                logits = (bits.astype(np.uint32)<<16).view(np.float32)
                m = row['measured']
                assert (name,i)==(m['file'],m['row']) and key not in verified
                assert logits.argmax()==m['first']==parent['first_id']
                assert m['first_logit']==logits.max() and row['generated_ids']==parent['ids']
                assert row['free']==parent['text'] and row['input_ids']==parent['input_ids'] and row['eos']==parent['eos']
                np.testing.assert_array_equal(logits[fine],m['fine'])
                np.testing.assert_array_equal(logits[raw_basic],m['basic'])
                np.testing.assert_array_equal(logits[fine]-logits[lex['basic'][row['R']]],row['margin'])
                grouped = [np.logaddexp.reduce(logits[ix].astype('float64')) for ix in choice]
                errors.append(np.max(np.abs(np.array(grouped)-parent['scores'])))
                verified.add(key)
    assert verified==set(by_id) and max(errors)<1e-5
    by_name={(r['noun'],r['frame']):r for r in rows}
    sample_ids=[]
    for f,seal in enumerate(read(D/'forecast-seal.json')):
        assert file_sha(D/f'forecast-from-{f}.jsonl')==seal['sha']
        fit=set(seal['fit_ids'])
        assert not set(seal['test_target_ids']) & (fit|set(seal['source_test_ids']))
        preds=lines(D/f'forecast-from-{f}.jsonl')
        train=[by_id[k] for k in fit]
        for p in preds:
            t=by_id[p['target_id']]
            s=by_id[p['source_id']]
            wrong=by_name[p['donor'],f]
            assert wrong['family_id']!=t['family_id'] and wrong['R']==s['R']==t['R']
            vals={k:np.mean([v['margin'] for v in train if v['R']==t['R'] and v['frame']==k],axis=0) for k in (0,1)}
            for key,v in [('own',s),('wrong',wrong)]:
                np.testing.assert_allclose(vals[1-f]+seal['slope']*(v['margin']-vals[f]),p['forecasts'][key],atol=1e-9)
            for key,pred in p['forecasts'].items():
                diff=np.array(t['margin'])-pred
                assert abs(t['errors']['centred'][key]-float(np.std(diff)))<1e-9
                assert abs(t['errors']['raw'][key]-float(np.linalg.norm(diff)/np.sqrt(len(diff))))<1e-9
        orders=sorted((by_id[p['target_id']] for p in preds),key=lambda r:r['errors']['centred']['wrong']-r['errors']['centred']['own'])
        sample_ids.extend([orders[0]['case_id'],orders[1]['case_id'],orders[-1]['case_id']])
    sample_ids.extend(r['case_id'] for r in rows if r['noun']=='aluminium foil')
    sample_ids.append(next(r['case_id'] for r in rows if not r['forecast']))
    save(D/'validation.json',dict(cases=len(verified),families=conclusion['count'],full_logits=len(verified)*cap['vocab'],group_error=float(max(errors)),forecast_targets=2*conclusion['count'],first_ids=len(verified),unchanged_after_retry=all(file_sha(D/n)==h for n,h in read(D/'capture-retry.json')['before'].items())))
    save(D/'view-check.json',dict(page=PAGE,samples=list(dict.fromkeys(sample_ids))))
    save(D/'lookup.json',[dict(id=r['case_id'],name=r['noun'],aliases=[r['sense']],measured=True) for r in rows])
    tpl=Path(__file__).with_name('fine_colour_view.html').read_text('utf8')
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    data=json.dumps(dict(rows=rows,words=lex['words'],basic=COLORS),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    html=tpl.replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',data)
    html+='<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>'
    (D/PAGE).write_text(html,'utf8')
    print(read(D/'validation.json'))
if __name__=='__main__':
    review()
