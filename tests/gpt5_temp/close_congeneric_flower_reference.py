"""Verify the actual native rows and publish supplementary files for one completed run."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import sqlite3
import sys
from urllib.request import Request
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from congeneric_flower_material import OUT, DATA
import congeneric_flower_reference as F
from congeneric_flower_index import build, EXTENSION
from deploy.test_archive_client import Client,save
from deploy.storage_policy import checked_dir
from shared.dist_protocol.test_archive import file_sha


def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(line) for line in p.read_bytes().splitlines()]


def verify(w):
    from transformers import AutoTokenizer
    checked_dir(OUT,100*2**20,operation='同属查询事后核对')
    plan=read(w/'protocol.json')
    questions={q['case_id']:q for q in rows(w/'questions.jsonl')}
    rr=rows(w/'case_results.jsonl')
    rep=read(w/'conclusion.json')
    assert rep['state']=='completed' and len(rr)==len(questions)==len({r['case_id'] for r in rr})==rep['prepared']
    units=plan['analysis']['selection']['candidates']['units']
    tok=AutoTokenizer.from_pretrained(F.B.MODEL,local_files_only=True)
    eos=read(Path(F.B.MODEL)/'generation_config.json')['eos_token_id']
    eos={eos} if isinstance(eos,int) else set(eos)
    html=(w/'object-source-3d.html').read_text(encoding='utf8')
    data=json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>',html,re.S).group(1))
    views={x['id']:x for x in data['rows']}
    assert units==data['units'] and len(views)==len(rr)
    native={}
    for f in sorted(w.glob('*-B39.npz')):
        with np.load(f,allow_pickle=False) as z:
            ids=z['ids']
            for name,width in [('g',17408),('u',17408),('a',17408),('post',5120),('y',5120)]:
                mat=z[name]
                assert mat.dtype==np.uint16 and mat.shape==(len(ids),width)
                if name in ('g','u','a'):
                    actual=(mat[:,units].astype(np.uint32)<<16).view(np.float32)
                    display=np.array([views[v]['field'][name] for v in ids])
                    assert np.array_equal(actual,display)
            for i,ident in enumerate(ids):
                assert ident not in native
                native[str(ident)]=(f.relative_to(ROOT).as_posix(),i)
    assert set(native)=={r['case_id'] for r in rr if not r.get('missing')}
    n_pairs=0
    for r in rr:
        ident=r['case_id'];q=questions[ident];v=views[ident];inp=q['input_ids']
        assert inp==tok.encode(q['actual_input'],add_special_tokens=False)
        assert v['p']==len(inp)-1 and v['token']==inp[-1] and v['input']==q['prompt']==r['input']
        assert v['text']==r.get('output') and v['ids']==r.get('generated_ids') and v['missing']==r.get('missing')
        if ident in native:
            ids=r['generated_ids'];assert ids[0]==r['first_token_id'] and len(ids)<=F.S.CAP
            assert r['eos']==(ids[-1] in eos) and not any(x in eos for x in ids[:-1])
            assert tok.decode(ids[:-1] if r['eos'] else ids,skip_special_tokens=False)==r['output']
            assert r['correct']==(r['eos'] and r['output']==q['expected'])
        else:assert v['field'] is None and v['missing'] and v['reason']
        if q['card']=='linked':
            b=questions[ident.removesuffix('linked')+'masked']
            assert len(inp)==len(b['input_ids']) and q['key_positions']==b['key_positions']
            changed=[j for j,(x,y) in enumerate(zip(inp,b['input_ids'],strict=True)) if x!=y]
            assert changed==q['key_positions'] and len(changed)==2
            assert all(tok.decode([b['input_ids'][j]]).strip()=='X' for j in changed)
            n_pairs+=1
    stages={s:{q['family_id'] for q in questions.values() if q['stage']==s} for s in ('discovery','held')}
    assert not stages['discovery'] & stages['held']
    old=set()
    for prior in ('run-clei57xs','run-30n_y8il','run-2pbqgnii'):
        old.update(q['noun'].split()[0] for q in rows(w.parent/prior/'questions.jsonl'))
    assert not old.intersection(stages['discovery']|stages['held'])
    for s in stages:
        assert F.score([r for r in rr if r['case_id'] in native and r['cohort']==s])==rep['stages'][s]
    edit_count=0
    for path in w.glob('head-path-*.npz'):
        results={r['case_id']:r for r in rr}
        with np.load(path,allow_pickle=False) as z:
            assert z['channels'].shape==(len(z['ids']),128) and np.array_equal(z['units'],units)
            for j,ident in enumerate(z['ids']):
                arm=results[str(ident)]['intervention']
                assert np.array_equal(z['weights'][j],arm['head_mass']) and np.array_equal(z['head_dose'][j],arm['head_doses'])
                assert np.array_equal(z['native_gua'][j],np.array([views[str(ident)]['field'][k] for k in ('g','u','a')]).T)
                edit_count+=1
    assert edit_count==sum(bool(r.get('intervention')) for r in rr)
    build(w,questions,rr,native,rep['run'])
    browser=read(OUT/'browser-check.json')
    assert browser['cases']==len(rr) and browser['locked'] and not browser['errors']
    for field,point in browser['points'].items():
        assert point['point']['z']==views[browser['sample']]['field'][field][units.index(point['point']['y'])]
    cnt=Counter(q['noun'] for q in questions.values())
    with sqlite3.connect(EXTENSION) as con:
        count=con.execute('SELECT count(*) FROM aliases').fetchone()[0]
        assert count==len(cnt)
    save(OUT/'native-verification.json',dict(questions=len(rr),genera={s:len(gs) for s,gs in stages.items()},
        measured=len(native),missing=len(rr)-len(native),checked_key_pairs=n_pairs,readout='last prompt token',
        bf16_columns={'g':17408,'u':17408,'a':17408,'post':5120,'y':5120},displayed_values=len(native)*len(units)*3,
        edited_inputs=edit_count,source_index=file_sha(DATA/'object-colour.sqlite3'),extension=file_sha(EXTENSION),
        decoded=True,browser=True,recomputed_all_gates=True))
    print('Verified',len(native),'fields;',n_pairs,'matched cards;',edit_count,'edited cases.',flush=True)


def submit(w,token):
    c=Client(token_file=token);run=read(w/'conclusion.json')['run']
    old=c.request('/runs/'+run+'/receipt?verify=true')
    assert old['readback_verified']
    spec=read(w/'archive-files.json')
    src=[(OUT/'native-verification.json','audit'),(OUT/'browser-check.json','browser-check'),
         (OUT/'order-audit/conclusion.json','order'),(OUT/'order-audit/closeout.json','ordinal-receipt'),
         (EXTENSION,'index'),(OUT/'同属植物辨名和花色查表-结果.md','results-notes'),
         (ROOT/'tests/gpt5/congeneric_flower_index.py','index-builder'),(ROOT/'tests/gpt5/build_object_colour_index.py','index-query'),
         (Path(__file__),'recheck')]
    dst={'audit':'native-verification.json','browser-check':'browser-check.json','index':'congeneric-colour-extension.sqlite3',
         'results-notes':'research-report.md','index-builder':'congeneric_flower_index.py','index-query':'build_object_colour_index.py','recheck':'verify-replay.py',
         'order':'secondary-order-analysis.json','ordinal-receipt':'secondary-order-receipt.json'}
    for original,tag in src:
        n=dst[tag]
        if tag=='results-notes':
            body=original.read_text(encoding='utf8').replace('../../routine-work/'+w.name+'/','').replace('order-audit/conclusion.json','secondary-order-analysis.json')
            (w/n).write_text(body,encoding='utf8')
        else:shutil.copyfile(original,w/n)
        spec['files'].append(dict(path=n,role='derived' if tag in ('index','results-notes') else 'reproducibility',retention='important'))
    for replay in sorted(w.glob('head-channels-*.html')):
        spec['files'].append(dict(path=replay.name,role='derived',retention='important'))
    save(w/'review-files.json',spec)
    local={a['path']:file_sha(w/a['path']) for a in spec['files'] if a['retention']!='scratch'}
    if {a['name']:a['sha256'] for a in old['artifacts']}!=local:
        c.submit(run,w/'review-files.json','completed','同属辨名和花色查表；附冻结检验、负结果、原生逐题数据、可查询索引及三维核验。',old['manifest_sha256'])
    ack=c.request('/runs/'+run+'/receipt?verify=true');assert ack['readback_verified']
    assert {a['name']:a['sha256'] for a in ack['artifacts']}==local
    for a in ack['artifacts']:
        with c.http.open(Request(c.base+'/api/test-archive/objects/'+a['sha256'],headers=c.auth),timeout=180) as stream:
            assert hashlib.file_digest(stream,'sha256').hexdigest()==local[a['name']]
    save(OUT/'verified-receipt.json',dict(run=run,receipt=ack['receipt_sha256'],artifacts=len(local),evidence=ack['evidence_status']))
    print(run,len(local),ack['evidence_status'],flush=True)


if __name__=='__main__':
    work=Path(sys.argv[2]).resolve(strict=True)
    if sys.argv[1]=='verify':verify(work)
    elif sys.argv[1]=='submit':submit(work,sys.argv[3])
    else:raise SystemExit('use verify or submit')
