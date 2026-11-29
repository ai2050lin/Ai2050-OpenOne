"""Link standard flag renderings, individual model answers, and all native B39 units."""
import base64
from collections import Counter
import io
import json
from pathlib import Path
import sqlite3
import sys
from zipfile import ZipFile
import zlib
import numpy as np
from PIL import Image
from flag_corner_material import ROOT,MAT,OUT,rows,read,save,checked_dir

def b64(raw):return base64.b64encode(raw).decode('ascii')

def lookup(name):
    db=OUT/'flags.sqlite3'
    with sqlite3.connect(db.as_uri()+'?mode=ro',uri=True) as con:
        con.row_factory=sqlite3.Row
        for r in con.execute('SELECT * FROM flags WHERE historical=? COLLATE NOCASE OR name=? COLLATE NOCASE OR code=? COLLATE NOCASE',(name,name,name)):
            qs=[dict(q) for q in con.execute('SELECT * FROM answers WHERE code=?',(r['code'],))]
            print(json.dumps(dict(flag=dict(r),questions=qs),ensure_ascii=False))

def build(w):
    from flag_corner_qwen import gate
    checked_dir(w,150*2**20,operation='逐题与图样、原生三维和索引的复核')
    qs={q['case_id']:q for q in rows(OUT/'questions.jsonl')};rr=rows(w/'case_results.jsonl');report=read(w/'conclusion.json')
    by={r['case_id']:r for r in rr}
    assert len(qs)==len(by)==len(rr) and qs.keys()==by.keys()
    native={};limits={k:0 for k in 'gua'};vocabulary=0;count=0
    examples={}
    for f in sorted(w.glob('*-B39.npz')):
        with np.load(f) as z,np.load(w/f.name.replace('-B39','-vocab')) as logits:
            ids=z['ids'].tolist();assert ids==logits['ids'].tolist()
            scores=(logits['bits'].astype(np.uint32)<<16).view(np.float32)
            assert scores.argmax(1).tolist()==[by[i]['first_token_id'] for i in ids]
            vocabulary=scores.shape[-1];count+=len(ids)
            arrays={k:z[k] for k in 'gua'};assert all(x.shape==(len(ids),17408) and x.dtype==np.uint16 for x in arrays.values())
            for k,a in arrays.items():
                vals=(a.astype(np.uint32)<<16).view(np.float32);limits[k]=max(limits[k],float(abs(vals).max()))
            for j,key in enumerate(ids):
                native[key]={k:b64(zlib.compress(a[j].astype('<u2',copy=False).tobytes())) for k,a in arrays.items()}
                examples[key]={k:float((a[j,-1:].astype(np.uint32)<<16).view('f4')[0]) for k,a in arrays.items()}
    assert count==report['measured']
    for stage,res in report['gates'].items():assert gate([r for r in rr if r['stage']==stage and 'missing' not in r])==res
    records=rows(MAT/'case_results.jsonl');material=read(MAT/'conclusion.json')
    db=w/'flags.sqlite3'
    with sqlite3.connect(db) as c,ZipFile(OUT/'flagpedia-640.zip') as z:
        c.executescript('CREATE TABLE IF NOT EXISTS flags(historical TEXT PRIMARY KEY,code TEXT,name TEXT,old TEXT,modern TEXT,stage TEXT,missing TEXT); CREATE TABLE IF NOT EXISTS answers(code TEXT,case_id TEXT PRIMARY KEY,prompt TEXT,expected TEXT,output TEXT,eos INTEGER,missing TEXT,run TEXT,replay TEXT);')
        data=[]
        for r in records:
            item=dict(id=r['case_id'],code=r['code'],name=r.get('name'),old=r['old'],modern=r.get('modern'),missing=r['missing'],stage=r.get('stage'),pair=r.get('pair'),group=r.get('split_group'),xy=r.get('coords_xy'),rgba=r.get('rgba'),questions=[])
            c.execute('INSERT OR REPLACE INTO flags VALUES(?,?,?,?,?,?,?)',(item['id'],item['code'],item['name'],item['old'],item['modern'],item['stage'],json.dumps(item['missing'])))
            if r['image']:
                im=Image.open(io.BytesIO(z.read(r['image'])));im.thumbnail((200,135));buf=io.BytesIO();im.save(buf,format='PNG');item['thumb']=b64(buf.getvalue())
            for q in (v for v in qs.values() if v['code']==r['code']):
                key=q['case_id'];ans=by[key]
                item['questions'].append(dict(id=key,prompt=q['prompt'],token=q['input_ids'][-1],pos=len(q['input_ids'])-1,entity=q['entity_tokens'],answer=ans.get('output'),tokens=ans.get('generated_ids'),field=native.get(key),missing=ans.get('missing'),eos=ans.get('eos')))
                c.execute('INSERT OR REPLACE INTO answers VALUES(?,?,?,?,?,?,?,?,?)',(r['code'],key,q['prompt'],q['expected'],ans.get('output'),ans.get('eos'),ans.get('missing'),report['run'],'flag-replay.html#'+r['code']))
            data.append(item)
        assert c.execute('SELECT count(*) FROM flags').fetchone()[0]==len(records)
        assert c.execute('SELECT count(*) FROM answers WHERE output IS NOT NULL').fetchone()[0]==len(native)
        assert c.execute('pragma quick_check').fetchone()[0]=='ok'
    t=(ROOT/'tests/gpt5/flag_corner_replay.html').read_text(encoding='utf8')
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    t=t.replace('/*__PLOTLY__*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',lib.with_suffix('.js.LICENSE.txt').read_text(encoding='utf8'))
    packed=json.dumps(dict(flags=data,limits=limits),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    (w/'flag-replay.html').write_text(t.replace('__PAYLOAD__',packed),encoding='utf8')
    first=next(r for r in data if any(q['field'] for q in r['questions']));a=first['questions'][0];b=next(r for r in data if r!=first and any(q['field'] for q in r['questions']))
    held=next((r['code'] for r in data if r['questions'] and r['questions'][0]['missing']),None)
    save(w/'source-native-verification.json',dict(rows=len(records),agreements=material['eligible'],vocab=vocabulary,first_predictions=count,native_values=len(native)*17408*3,last_unit=examples[a['id']],example=first['code'],raw_corner=first['rgba'][-1],peer=b['code'],held=held,unlinked=next(r['id'] for r in data if not r['code'])))
    import shutil
    shutil.copyfile(db,OUT/'flags.sqlite3')
    save(OUT/'replay-location.json',dict(run=report['run'],file=str((w/'flag-replay.html').relative_to(ROOT))))

if __name__=='__main__':build(Path(sys.argv[1]).resolve(strict=True))
