"""Build a searchable annotation-only replay and validate raw vote, visibility and photo identity."""
from pathlib import Path
from collections import defaultdict
import base64
import gzip
import json
import shutil
import sqlite3
import sys
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from bird_part_material import ROOT,OUT,PARTS,read,save,file_sha,digest,checked_dir
from bird_part_sources import META
from bird_part_measure import dictionary,COLORS

def lookup(term):
    db=OUT/'lookup.sqlite3'
    if not db.is_file():return
    with sqlite3.connect(db.as_uri()+'?mode=ro',uri=True) as cx:
        cx.row_factory=sqlite3.Row
        if term.isdecimal():
            result=cx.execute('SELECT p.id,s.name,s.taxon,p.source,p.split FROM photo p JOIN species s ON s.id=p.species WHERE p.id=?',(int(term),))
        else:result=cx.execute('SELECT s.*,count(p.id) as photos,min(p.id) as sample FROM species s JOIN photo p ON s.id=p.species WHERE s.name=? COLLATE NOCASE OR s.taxon=? COLLATE NOCASE GROUP BY s.id',(term,term))
        for r in result:
            d=dict(r);d['replay']=str(OUT/'鸟种与部位-逐图3D.html')+'#'+str(d.get('sample') or d['id']);print(json.dumps(d,ensure_ascii=False))

def build():
    checked_dir(OUT,300*2**20,operation='核验鸟类原始标注并建立离线三维索引')
    rep=read(OUT/'conclusion.json');birds=read(OUT/'birds.json')
    labels=dictionary('attributes.txt') if (META/'attributes.txt').exists() else dictionary('attributes/attributes.txt')
    attrs=[(i,p,label.split('::')[1]) for p in PARTS for i,label in sorted(labels.items()) if label.startswith('has_'+p+'_color::')]
    remap={idx:j for j,(idx,p,col) in enumerate(attrs)};group={p:[j for j,(_,part,color) in enumerate(attrs) if part==p] for p in PARTS}
    raw=np.zeros((rep['images']+1,len(attrs)),np.uint8)
    with (META/'attributes/image_attribute_labels.txt').open('rb') as f:
        for row in f:
            bits=row.split()
            if not bits:continue
            a=int(bits[1])
            if a in remap:
                i,p,c=int(bits[0]),int(bits[2]),int(bits[3]);raw[i,remap[a]]=c+4*p
    assert (raw[1:]>0).all()
    info=[None];db=OUT/'lookup.sqlite3'
    with sqlite3.connect(db) as cx:
        cx.executescript('CREATE TABLE IF NOT EXISTS species(id INTEGER PRIMARY KEY, name TEXT,taxon TEXT, missing TEXT);CREATE TABLE IF NOT EXISTS photo(id INTEGER PRIMARY KEY,species INTEGER,source TEXT,split TEXT);CREATE INDEX IF NOT EXISTS photo_s ON photo(species);')
        for r in birds:cx.execute('INSERT OR REPLACE INTO species VALUES(?,?,?,?)',(r['id'],r['name'],r['taxon'],' | '.join(r['reasons'])))
        with gzip.open(OUT/'case_results.jsonl.gz','rt',encoding='utf8') as src:
            for row in src:
                r=json.loads(row);i=r['id'];assert i==len(info)
                vis=0
                for j,x in enumerate(r['parts']):
                    vis+=int(x['visible'])<<j
                    pos={attrs[k][2].replace('grey','gray') for k in group[x['part']] if raw[i,k]>=7}
                    want={c if c in COLORS else 'unmapped' for c in pos}
                    assert set(x['positive'])==want
                    expected=next(iter(want)) if len(want)==1 and 'unmapped' not in want and x['visible'] else None
                    assert x['strict']==expected
                info.append([r['sid'],r['photo'],int(r['split']=='train'),vis])
                cx.execute('INSERT OR REPLACE INTO photo VALUES(?,?,?,?)',(i,r['sid'],r['photo'],r['split']))
        assert cx.execute('SELECT COUNT(*) FROM photo').fetchone()[0]==rep['images'] and cx.execute('pragma quick_check').fetchone()[0]=='ok'
    actual=read(OUT/'held-check.json')
    failed=next(x for x in actual.values() if x['hold']['counter'] and not x['passes'])
    photo=failed['hold']['counter'][0];part=failed['parts'][0];ix=next(k for k in group[PARTS[part]] if raw[photo,k]>=7)
    payload=dict(B=birds,I=info,P=PARTS,A=attrs,R=base64.b64encode(raw.tobytes()).decode('ascii'),G=group,audit=read(OUT/'identity-audit.json')['extra'])
    template=(ROOT/'tests/gpt5/bird_part_replay.html').read_text(encoding='utf8');lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    view=template.replace('/*PLOT*/',lib.read_text(encoding='utf8')).replace('__DATA__',json.dumps(payload,separators=(',',':')).replace('<','\\u003c'))
    view+='\n<template id="license">'+lib.with_suffix('.js.LICENSE.txt').read_text(encoding='utf8').replace('<','&lt;')+'</template>'
    (OUT/'鸟种与部位-逐图3D.html').write_text(view,encoding='utf8')
    save(OUT/'validation.json',dict(photos=len(info)-1,species=len(birds),raw_votes=int(raw[1:].size),counter=photo,part=part,attribute=ix,
        code=int(raw[photo,ix]),visible=bool(info[photo][3]&(1<<part)),source=info[photo][1],species_name=birds[info[photo][0]-1]['name'],frozen_hash=file_sha(OUT/'train-selected.json')))
    with ZipFile(OUT/'source-annotations.zip','w',ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(META.rglob('*')):
            if f.is_file():z.write(f,f.relative_to(META).as_posix())
    return rep

if __name__=='__main__':build()
