"""Embed the measured coordinates and signed estimates for offline case retrieval."""
import base64
import gzip
import json
from pathlib import Path
import numpy as np
from colour_unit_community import OUT, ROOT, file_sha, lines, read, save

PAGE='物品原值-3D.html'


def render():
    rows=lines(OUT/'case_results.jsonl'); table={r['case_id']:r for r in rows}
    parent=read(OUT/'history.json')['parents']['photo_colour_native_coverage_v1']
    source=ROOT/parent['folder']/'case_results.jsonl'
    assert file_sha(source)==parent['files']['case_results.jsonl']
    gloss={(r['name'],r['sense']):r['gloss'] for r in lines(source)}
    for r in rows:
        if r['domain']=='object':
            r['gloss']=gloss.get((r['name'],r['family']))
    vectors={}
    for split in ['discovery','holdout']:
        with np.load(OUT/f'{split}-fields.npz',allow_pickle=False) as f:
            aa=f['a']; vv=f['attr']
            for j,cid in enumerate(f['ids'].tolist()):
                a=aa[j].astype('<u2');v=vv[j].astype('<f4')
                blob=gzip.compress(a.tobytes()+v.tobytes(),compresslevel=1,mtime=0)
                vectors[cid]=base64.b64encode(blob).decode('ascii')
    assert set(vectors)==set(table)
    template=Path(__file__).with_name('colour_community_view.html').read_text('utf8')
    js=lambda v:json.dumps(v,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    html=template.replace('/*ROWS*/',js(rows)).replace('/*VECTORS*/',js(vectors))
    (OUT/PAGE).write_text(html,encoding='utf8')
    save(OUT/'lookup.json',[dict(id=r['case_id'],name=r['name'],aliases=[r['source_case']],measured=True) for r in rows])
    examples=[]
    for source in ['flowers','objects','minerals']:
        r=next(r for r in rows if r['source']==source and r['native_valid'] and r['split']=='holdout' and r['assignment']=='name')
        with np.load(OUT/'holdout-fields.npz',allow_pickle=False) as z:
            j=r['row'];u=r['top_units'][0]
            a=(z['a'][j].astype(np.uint32)<<16).view(np.float32)
            examples.append(dict(case=r['case_id'],name=r['name'],unit=u,act=float(a[u]),attr=float(z['attr'][j,u]),
                                 token=r['input_token'],position=r['position'],output=r['first'],full=r['complete_answer']))
    save(OUT/'view-check.json',dict(examples=examples,cases=len(rows),units=17408))


if __name__=='__main__':
    render()
