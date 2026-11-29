"""Recompute held spectra and create a linked native-value browser for every specimen/patch."""
from collections import Counter,defaultdict
from pathlib import Path
import gzip
import json
import sqlite3
import numpy as np
from bird_spectra_pilot import D,ROOT
from bird_part_material import read,save,file_sha,digest,checked_dir

VIEW='独立标本的羽色光谱-3D.html'
def lookup(name):
    db=D/'voucher-lookup.sqlite3'
    if not db.exists():return
    with sqlite3.connect(db.as_uri()+'?mode=ro',uri=True) as cx:
        rows=cx.execute('select sp,sex,count(*),count(distinct individual),min(id),sum(scored) from patch where sp=? collate nocase or individual=? collate nocase group by sp,sex',(name,name))
        for sp,sex,n,i,key,s in rows:print(json.dumps(dict(species=sp,sex=sex,patch_rows=n,individuals=i,scored=s,replay=str(D/VIEW)+'#'+str(key)),ensure_ascii=False))

def build():
    checked_dir(D,150*2**20,operation='逐标本光谱与留出对照复算')
    source=D/'voucher-audit'
    m=read(source/'specimen-index.json');rep=read(source/'conclusion.json');q=read(D/'scale-audit/conclusion.json')
    assert rep['scored_genera']==q['scored_genera'] or min(rep['scored_genera'],q['scored_genera'])>=24
    with np.load(source/'specimen-curves.npz') as a:x=a['reflectance'];w=a['wavelengths'].tolist()
    rows=[json.loads(s) for s in gzip.open(source/'case_results.jsonl.gz','rt',encoding='utf8')]
    assert len(rows)==len(m)==len(x);norm=x/x.sum(1,keepdims=True);ids=defaultdict(list)
    stem={};addresses=defaultdict(set);signatures=defaultdict(set)
    for i,r in enumerate(m):
        for rec in r['identity_evidence']:
            if rec[1]:addresses[r['species'],r['sex'],rec[1]].add(r['individual'])
        signatures[x[i].tobytes()].add((r['species'],r['sex'],r['individual']))
        stem[r['species'],r['sex'],r['individual'],r['patch']]=i;ids[r['species'],r['sex']].append(i)
    mem=[];groups=defaultdict(list)
    for i,(rec,meta) in enumerate(zip(rows,m)):
        assert rec['row']==i and all(rec[k]==meta[k] for k in ('species','sex','individual','patch'))
        donors=[]
        if 'mse' in rec:
            assert meta['individual'] not in rec['donor_ids'] and len(set(rec['donor_ids']))==rec['support']
            donors=[stem[rec['species'],rec['sex'],k,rec['patch']] for k in rec['donor_ids']]
            assert np.isclose(np.square(norm[i]-norm[donors].mean(0)).mean(),rec['mse'][2],atol=1e-16,rtol=1e-10)
            flag=rec['mse'][2]<rec['mse'][3]
            groups[flag].append(i)
        mem.append([meta['species'],meta['sex'],meta['individual'],meta['patch'],meta['source_rows'],donors,rec.get('mse'),rec.get('missing')])
    picked=[ls[j] for flag in (True,False) if (ls:=groups[flag]) for j in sorted({0,len(ls)//2,len(ls)-1})]
    audited=[]
    for i in picked:
        rec=rows[i];sp,sx,ind,p=mem[i][:4];other=defaultdict(list)
        for j in ids[sp,sx]:
            if mem[j][2]!=ind:other[mem[j][2]].append(j)
        background=[]
        for (species,sex),members in ids.items():
            if sp==species or sex!=sx:continue
            picks=[j for j in members if mem[j][3]==p]
            if picks:background.append(norm[picks].mean(0))
        rs=[norm[i]-n for n in (np.mean(background,axis=0),np.mean([norm[v].mean(0) for v in other.values()],axis=0),norm[mem[i][5]].mean(0),np.mean([norm[j] for vs in other.values() for j in vs if mem[j][3]==rec['wrong']],axis=0))]
        assert np.allclose(np.mean(np.square(rs),axis=1),rec['mse'],atol=1e-17,rtol=1e-10);audited.append(i)
    demo=sorted({j for i in picked for j in [i,*mem[i][5]]})
    payload=dict(rows=mem,embedded={str(i):x[i].tolist() for i in demo},first=picked[0],counter=groups[False][0] if groups[False] else None,file=file_sha(source/'specimen-curves.npz'),w=w,limit=float(x.max()))
    template=(ROOT/'tests/gpt5/bird_spectrum_replay.html').read_text(encoding='utf8');lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    (D/VIEW).write_text(template.replace('/*PLOT*/',lib.read_text(encoding='utf8')).replace('__DATA__',json.dumps(payload,separators=(',',':')).replace('<','\\u003c'))+'\n<template>'+lib.with_suffix('.js.LICENSE.txt').read_text(encoding='utf8').replace('<','&lt;')+'</template>',encoding='utf8')
    with sqlite3.connect(D/'voucher-lookup.sqlite3') as cx:
        cx.executescript('CREATE TABLE IF NOT EXISTS patch(id INTEGER PRIMARY KEY,sp TEXT,sex TEXT,individual TEXT,part TEXT,source_rows TEXT,scored INTEGER);CREATE INDEX IF NOT EXISTS species_lookup ON patch(sp COLLATE NOCASE);CREATE INDEX IF NOT EXISTS individual_lookup ON patch(individual COLLATE NOCASE);')
        cx.executemany('INSERT OR REPLACE INTO patch VALUES(?,?,?,?,?,?,?)',((i,*r[:4],json.dumps(r[4]),int(bool(r[5]))) for i,r in enumerate(mem)))
        assert cx.execute('pragma quick_check').fetchone()==('ok',) and cx.execute('select count(*) from patch').fetchone()[0]==len(m)
    e=next(i for i in groups[True] if i not in demo)
    save(D/'validation.json',dict(checked=len(groups[True])+len(groups[False]),wrong_wins=len(groups[False]),scored_recalculated=audited,first=picked[0],first_name=mem[picked[0]][0],
        external=e,last=float(x[e,-1]),first_value=float(x[picked[0],0]),cross_individual_identical_curve_groups=sum(len(v)>1 for v in signatures.values()),ambiguous_individual_ids=sum(len(v)>1 for v in addresses.values()),
        file=str(source/'specimen-curves.npz'),shape=list(x.shape),units='numerical units as stored in workbook; absolute percentage interpretation unresolved'))
if __name__=='__main__':build()
