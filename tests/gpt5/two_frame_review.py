"""Audit archived IDs and BF16 slices, and build the standalone paired-item viewer."""
from collections import Counter
import base64
import json
from pathlib import Path
import numpy as np
from two_frame_history import D,BASE,ALT,ROOT,read,save,file_sha
from unaided_colour_memory import COLORS,lines
from b29_cache_review import PAGE
from two_frame_measure import CAT

def review():
    from transformers import AutoTokenizer
    from unaided_colour_memory import MODEL
    from unaided_bilingual_score import extract
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    rr=lines(D/'case_results.jsonl');items=lines(D/'pairs.jsonl')
    lookup={r['case_id']:r for r in rr}
    con=read(D/'conclusion.json');known={p.name:read(p/'native.json') for p in (BASE,D)}
    material={q['case_id']:q for q in lines(D/'panel.jsonl')};available={}
    for p in (BASE,D):
        orig={q['case_id']:q for q in lines(p/'questions.jsonl')}
        for a in lines(p/'native-answers.jsonl'):
            q=orig[a['case_id']];available[p.name,q['case_id']]=(q,a)
    seen=Counter()
    with np.load(D/'position-fields.npz') as archive:
        x=archive['bf16']
        assert x.shape==(len(rr),2,5120) and x.dtype==np.uint16
        assert archive['ids'].tolist()==[r['case_id'] for r in rr]
        groups={}
        for r in rr:
            key=r['case_id'];q=material[key];old=r['parent_id'];p=BASE if old else D
            parent,a=available[p.name,old or key]
            assert q['input_ids']==r['input_ids']==parent['input_ids']
            assert tok.encode(r['actual_input'],add_special_tokens=False)==r['input_ids']
            assert (a['generated_ids'],a['scores'],a['eos'])==(r['ids'],r['scores'],r['eos'])
            assert tok.decode(r['ids'][:-1] if r['eos'] else r['ids'],skip_special_tokens=False)==r['text']
            assert tok.decode(r['ids'][:1])==a['first_text']
            h,lang,_=extract(r['text'],r['eos'])
            assert r['hue']==(h if lang=='English' else None)
            groups.setdefault((p,r['source_field']),[]).append(r)
        for (p,n),members in groups.items():
            assert file_sha(p/n)==known[p.name]['files'][n]
            with np.load(p/n) as sub:
                for r in members:
                    j=r['source_row'];i=r['row']
                    assert sub['ids'][j]==(r['parent_id'] or r['case_id'])
                    for k,(field,site) in enumerate([('after20',1),('after39',3)]):
                        assert np.array_equal(x[i,k],sub[field][j,site])
        def decoded(bits):
            return (bits.astype(np.uint32)<<16).view(np.float32).tolist()
        tests={}
        for m in items:
            assert len(m['answers'])==2
            a,b=[lookup[i] for i in m['answers']]
            assert (a['noun'],a['frame'],b['noun'],b['frame'])==(m['noun'],0,m['noun'],1)
            u,v=a['hue'],b['hue']
            key=CAT[3] if u is None or v is None else CAT[2] if u!=v else CAT[1] if u!=m['R'] else CAT[0]
            assert key==m['category']
            if m['primary']:seen[key]+=1
            for tag,ok in [(key,True),(a['source'],True),('alternate',all(m['alternate'])),('missing_alt',not all(m['alternate']))]:
                if ok and tag not in tests:tests[tag]=m
        if con['calibrated']:assert seen==Counter(con['paired']['全家族代表']['counts'])
        ids=dict.fromkeys(i for m in tests.values() for i in m['answers'])
        examples=[]
        for i in ids:
            row=lookup[i]['row'];examples.append(dict(id=i,fields=[decoded(x[row,k,[0,127,512,5119]]) for k in range(2)]))
    counts=dict(questions=len(rr),families=sum(seen.values()),coords=int(x.size),
        field_hash=file_sha(D/'position-fields.npz'),eligibility=con['calibrated'],sources=len(groups),scores_verified=len(rr)*11)
    save(D/'validation.json',counts);save(D/'view-check.json',dict(samples=examples,page=PAGE))
    indexed=[dict(id=r['case_id'],name=r['noun'],aliases=[m['sense']],measured=True) for m in items for r in [lookup[i] for i in m['answers']]]
    save(D/'lookup.json',indexed)
    db=dict(rows=rr,items=items,colours=COLORS,calibrated=con['calibrated'])
    libs=ROOT/'frontend/node_modules';plot=libs/'plotly.js/dist/plotly-gl3d.min.js'
    text=Path(__file__).with_name('two_frame_view.html').read_text('utf8')
    text=text.replace('/*PLOT*/',plot.read_text('utf8')).replace('/*ZIP*/',(libs/'fflate/umd/index.js').read_text('utf8'))
    text=text.replace('__RAW__',base64.b64encode((D/'position-fields.npz').read_bytes()).decode())
    text=text.replace('__DATA__',json.dumps(db,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c'))
    for lic in (plot.with_suffix('.js.LICENSE.txt'),libs/'fflate/LICENSE'):
        text+='<template>'+lic.read_text('utf8').replace('<','&lt;')+'</template>'
    (D/PAGE).write_text(text,'utf8');print(counts)
if __name__=='__main__':review()
