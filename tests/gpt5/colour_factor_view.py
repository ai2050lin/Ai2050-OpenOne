"""Portable all-unit factor replay with no network dependency."""
import base64
import gzip
import json
from pathlib import Path
import numpy as np
from colour_activation_readout import OUT, PARENT, lines, read, save

PAGE='物品原值-3D.html'


def pack(data):
    return base64.b64encode(gzip.compress(data,compresslevel=1,mtime=0)).decode('ascii')


def render():
    rs=lines(OUT/'case_results.jsonl')
    src={r['case_id']:r for r in rs};encoded={}
    checks=[]
    for split in ('discovery','holdout'):
        with np.load(PARENT/f'{split}-fields.npz',allow_pickle=False) as p, np.load(OUT/f'{split}-sensitivity.npz',allow_pickle=False) as f:
            lookup={cid:i for i,cid in enumerate(p['ids'].tolist())};a=p['a'];g=f['g']
            for j,cid in enumerate(f['ids'].tolist()):
                aa=a[lookup[cid]].astype('<u2');gg=g[j].astype('<f4')
                encoded[cid]=pack(aa.tobytes()+gg.tobytes())
                r=src[cid]
                if r['scores'] and r['name'] in ('hill','Graderia scabra','cement'):
                    v=r['scores']['only_g'];k=v['worst_unit']
                    checks.append(dict(case=cid,name=r['name'],unit=k,act=float((aa.astype(np.uint32)<<16).view(np.float32)[k]),
                        grad=float(gg[k]),s=v['worst_true'],forecast=v['worst_prediction'],
                        token=r['input_token'],position=r['position'],first=r['first'],full=r['complete_answer']))
    fit=read(OUT/'fit.json')['groups']
    with np.load(OUT/'frozen-factors.npz',allow_pickle=False) as f:
        for i,k in enumerate(f['labels'].tolist()):
            fit[k]['blob']=pack(np.stack([f[n][i] for n in ('a','g','s','direction')]).astype('<f8').tobytes())
    assert set(encoded)==set(src) and len(checks)==3
    js=lambda v:json.dumps(v,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    template=Path(__file__).with_name('colour_factor_view.html').read_text('utf8')
    (OUT/PAGE).write_text(template.replace('/*ROWS*/',js(rs)).replace('/*MEANS*/',js(fit)).replace('/*BINARY*/',js(encoded)),encoding='utf8')
    save(OUT/'lookup.json',[dict(id=r['case_id'],name=r['name'],aliases=[r['source_case']],measured=True) for r in rs])
    save(OUT/'view-check.json',dict(cases=len(rs),examples=checks,missing=next(r['case_id'] for r in rs if not r['native_valid']),
                                    unscored=next(r['case_id'] for r in rs if r['native_valid'] and not r['scores'])))


if __name__=='__main__':
    render()
