"""Attach same-question, local-coordinate writer views to the existing private analysis."""
from pathlib import Path
import json
import shutil
import sys

import numpy as np
import no_report_b38_order_writers as study
from green_source_shape_technical import CENTER,TOKEN_FILE,Center,Client,assert_closed,file_sha,read,readback,save,write_questions
from white_source_shape_field_preflight import lines


OUT=study.OUT
TEMPLATE=study.HERE/'no_report_writer_replay.html'


def build():
    source=read(study.crossover.OUT/'run-location.json')
    raw=Path(read(Path(source['record'])/'review.json')['scratch'])
    parents={a['name']:a['sha256'] for a in read(Path(source['record'])/'server-receipt.json')['artifacts']}
    r=read(OUT/'server-receipt.json')
    local={a['name']:a['sha256'] for a in r['artifacts']}
    assert file_sha(OUT/'case_results.jsonl')==local['case_results.jsonl'] and file_sha(raw/'questions.jsonl')==parents['questions.jsonl']
    rows=lines(OUT/'case_results.jsonl')
    qs={q['case_id']:q for q in lines(raw/'questions.jsonl')}
    lib=study.HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    html=TEMPLATE.read_text(encoding='utf8').replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8'))
    payload=json.dumps(rows,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    (OUT/'writers-3d.html').write_text(html.replace('__DATA__',payload),encoding='utf8')
    samples=[]
    names=[]
    for noun in ('bandage','polar bear'):
        pair=next(row for row in rows if row['noun']==noun and row['frame']==0)
        for cid,(fname,idx) in zip(pair['arms'],pair['native'],strict=True):
            q=qs[cid];path=raw/fname
            assert file_sha(path)==parents[fname]
            with np.load(path,allow_pickle=False) as z:
                assert z['ids'].tolist()[idx]==cid and z['sites'][idx].tolist()==q['sites']
                bits=z['b38_G_U_A'][idx]
                scores=(bits.astype(np.uint32)<<16).view(np.float32)
            site=q['sites'][-1]
            points=[dict(position=site,token_id=q['input_ids'][site],layer=38,index=u,part='mlp',measure=label,value=float(scores[n,u]))
                    for u in pair['units'] for n,label in enumerate(('G 门控前值','U 值投影','A 门控乘积'))]
            name=f'case-replay-{cid}.json'
            save(OUT/name,dict(schema='fleet_case_replay.v1',case_id=cid,token_ids=q['input_ids'],points=points,
                               missing=['仅展示答词前 B38 的八个候选。完整 B38 与四个位置的残差保存在上游同题分片。']))
            names.append(name)
            samples.append(q)
    write_questions(OUT/'replay-case.jsonl',samples)
    for p in (Path(__file__),TEMPLATE):shutil.copyfile(p,OUT/p.name)
    return {**{n:'derived' for n in names},'writers-3d.html':'derived','replay-case.jsonl':'case_results',
            TEMPLATE.name:'reproducibility',Path(__file__).name:'script'}


def attach():
    extra=build()
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE)
    assert_closed(center)
    receipt=cli.request('/runs/'+study.RUN+'/receipt?verify=true')
    assert receipt['readback_verified'] and receipt['receipt_sha256']==read(OUT/'server-receipt.json')['receipt_sha256']
    files={a['name']:a for a in receipt['artifacts']}
    if set(extra)<=set(files):
        assert all(file_sha(OUT/n)==files[n]['sha256'] for n in extra)
        return readback(center,OUT,study.RUN,receipt)
    assert not set(extra).intersection(files)
    manifest=read(OUT/'archive-files.json')
    manifest['files'].extend(dict(path=n,role=v,retention='core') for n,v in extra.items())
    save(OUT/'replay-manifest.json',manifest)
    save(OUT/'pre-replay-receipt.json',receipt)
    newer=cli.submit(study.RUN,OUT/'replay-manifest.json','completed','追加同题分解量回放和四道真实原题的中心格式 B38 原值回放。',
                     parent_manifest_sha=receipt['manifest_sha256'])
    actual={a['name']:a for a in newer['artifacts']}
    assert all(actual[k]==v for k,v in files.items()) and len(actual)==len(files)+len(extra)
    readback(center,OUT,study.RUN,newer)
    print('Verified revised replay',len(actual),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='build':build()
    elif sys.argv[1]=='attach':attach()
    else:raise ValueError('Unknown operation')
