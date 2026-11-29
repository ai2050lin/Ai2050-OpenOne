"""Independently reconstruct each family contrast and retain per-token native coordinates for 3D."""
import base64
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from b29_cache_review import PAGE
from lexicon_specificity_material import decode
from neutral_request_material import D, ROOT, PREVIOUS, MODEL, read, save, lines, file_sha


def review():
    con=read(D/'conclusion.json');rs=lines(D/'case_results.jsonl');bank=read(D/'word-bank.json')
    spec=read(D/'score-fields.json');target=spec['targets'];forms=spec['words'];wi={w:j for j,w in enumerate(forms)}
    by={r['case_id']:r for r in rs};pairs=defaultdict(dict)
    groups=[target]+[[spec['foils'][w][j] for w in target] for j in range(3)]
    native={};field_limit=[0.,0.];word_limit=[0.,0.];effect_limit=[0.,0.]
    case_bits={};reconstructed=0;maxerr=0.
    tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    for n,sha in read(D/'vocab.json')['files'].items():
        assert file_sha(D/n)==sha
        with np.load(D/n) as z:
            for j,k in enumerate(z['ids'].tolist()):
                b=z['bf16'][j];x=decode(b);r=by[k];assert (r['source']['file'],r['source']['row'])==(n,j)
                record=np.asarray(r['chosen_logits']);assert np.array_equal(x[spec['ids']],record)
                assert tk.decode(r['generated'][:-1] if r['eos'] else r['generated'],skip_special_tokens=False)==r['output']
                assert r['generated'][0]==x.argmax()
                z0=float(np.logaddexp.reduce(x));maxerr=max(maxerr,abs(z0-r['logz']))
                if r['arm']!='anchor':pairs[r['id']][r['arm']]=k
                case_bits[k]=np.array([[x[bank['features'][w]['id']] for w in group] for group in groups])
                r['first_text']=tk.decode([r['first']],skip_special_tokens=False)
                r['field_tokens']=[dict(index=i,id=r['input_ids'][i],text=tk.decode(r['input_ids'][i:i+1],skip_special_tokens=False)) for i in r['sites']]
                word_limit=[min(word_limit[0],float(case_bits[k].min())),max(word_limit[1],float(case_bits[k].max()))]
                reconstructed+=record.size
    direct=[]
    for k,arms in pairs.items():
        c,w=[by[arms[a]] for a in ('color','word')]
        c['peer']=w['case_id'];w['peer']=c['case_id']
        assert len(c['input_ids'])==len(w['input_ids']) and [i for i,(a,b) in enumerate(zip(c['input_ids'],w['input_ids'])) if a!=b]==[c['request_position']]
        delta=case_bits[c['case_id']]-case_bits[w['case_id']]-(c['logz']-w['logz'])
        diff=delta[0]-delta[1:].mean(axis=0)
        for r in (c,w):
            maxerr=max(maxerr,float(np.max(np.abs(diff-r['effect']['net']))),abs(float(diff.mean())-r['effect']['mean']))
        direct.append(diff);allvals=np.concatenate((delta[0],delta[1:].mean(axis=0),diff))
        effect_limit=[min(effect_limit[0],float(allvals.min())),max(effect_limit[1],float(allvals.max()))]
    assert abs(np.mean(direct)-con['descriptive']['mean'])<1e-11 and maxerr<1e-9
    for n,sha in read(D/'native.json')['files'].items():
        assert file_sha(D/n)==sha
        with np.load(D/n) as z:
            for j,k in enumerate(z['ids'].tolist()):
                r=by[k];assert (r['field']['file'],r['field']['row'])==(n,j);native[k]={}
                for key in ('after20','after39'):
                    bits=z[key][j];assert bits.shape==(4,5120) and bits.dtype==np.uint16
                    val=decode(bits);field_limit=[min(field_limit[0],float(val.min())),max(field_limit[1],float(val.max()))]
                    native[k][key]=[base64.b64encode(row.astype('<u2').tobytes()).decode() for row in bits]
    eligible=[r for r in rs if r['arm']=='color']
    samples=[min(eligible,key=lambda r:r['effect']['mean']),max(eligible,key=lambda r:r['effect']['mean']),
             next(r for r in rs if r['arm']=='word'),next(r for r in rs if r['arm']=='anchor')]
    samples={r['case_id']:r for r in samples}
    anchors={}
    for k in samples:
        anchors[k]={}
        for layer,base in native[k].items():
            anchors[k][layer]=[decode(np.frombuffer(base64.b64decode(b),dtype='<u2'))[[0,401,5119]].tolist() for b in base]
    save(D/'view-check.json',dict(page=PAGE,samples=list(samples),anchors=anchors))
    save(D/'lookup.json',[dict(name=r['noun'],id=r['case_id'],measured=True) for r in rs])
    data=dict(rows=rs,native=native,groups=groups,word_order=forms,ids=spec['ids'],word_range=word_limit,field_range=field_limit,effect_range=effect_limit)
    j=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    page=Path(__file__).with_name('neutral_request_view.html').read_text('utf8').replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',j)
    (D/PAGE).write_text(page+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>','utf8')
    v=dict(cases=len(rs),families=len(pairs),native_logits=reconstructed,full_vocab_values=len(rs)*151936,field_coordinates=len(rs)*4*2*5120,
           checked_family_words=len(pairs)*len(target),max_error=maxerr)
    save(D/'validation.json',v);print(v,flush=True)


if __name__=='__main__':review()
