"""Recompute object/photo scores from the source annotations and build a paired native replay."""
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import numpy as np
from within_class_colour import ROOT,OUT,SOURCE,COLORS,read,rows,save,file_sha

DB=OUT/'sibling-colour.sqlite3'
def lookup(term):
    if not DB.is_file():return
    with sqlite3.connect(DB.resolve().as_uri()+'?mode=ro',uri=True) as con:
        con.row_factory=sqlite3.Row
        result=[dict(r) for r in con.execute('SELECT * FROM cases WHERE sense=? OR noun=? COLLATE NOCASE OR parent=? OR qid=?',(term,term,term,term))]
        if result:print(json.dumps(dict(within_parent=result),ensure_ascii=False))

def generate():
    src={r['case_id']:r for r in rows(SOURCE/'case_results.jsonl')}
    qs={r['case_id']:r for r in rows(OUT/'questions.jsonl')};rr=rows(OUT/'case_results.jsonl');m=read(OUT/'matching-before-outcomes.json')
    discovered={r['case_id']:r for r in rr if 'missing' not in r}
    pairs={p[k]:p for p in m['pairs'] for k in ('a','b')};measured_ids={r['id'] for r in discovered.values()}
    assert len(rr)==len(qs)
    if 'reserve_missing' in read(OUT/'conclusion.json')['panels']:
        assert all(pairs[r['id']]['stage']=='discovery' for r in discovered.values())
    # Verify held object identities and their complete colour labels from the original TSV, independently of the matcher.
    photo={}
    with gzip.open(OUT/'held-image-evidence.tsv.gz','rt',encoding='utf8') as inp:
        for row in csv.DictReader(inp,delimiter='\t'):
            key=(int(row['image_id']),int(row['object_id']));assert key not in photo;photo[key]=(row['synset'],row['colours'])
    all_labels=defaultdict(list);verified_images=set();seen=set()
    with gzip.open(SOURCE/'photo-instances.tsv.gz','rt',encoding='utf8') as inp:
        for row in csv.DictReader(inp,delimiter='\t'):
            sense=row['synsets']
            if sense not in measured_ids:continue
            iid=int(row['image_id']);oid=int(row['object_id']);key=(iid,oid)
            isheld=int.from_bytes(hashlib.blake2s(str(iid).encode()).digest()[:4],'big')%5==0
            if not isheld:assert key not in photo;continue
            assert photo[key]==(sense,row['basic_colors']) and key not in seen
            seen.add(key);all_labels[sense].append(row['basic_colors'].split('|'));verified_images.add(iid)
    assert len(photo)==len(seen)
    ar=read(OUT/'protocol.json')['acquisition'];configured=read(SOURCE/'protocol.json')['analysis']['selection'];built={};table=[]
    with np.load(SOURCE/'native.npz',allow_pickle=False) as z:
        arrays={k:z[k] for k in z.files}
    native_ids=[];native_rows=[]
    for key,r in discovered.items():
        parent=src[key];q=qs[key];i=parent['native_row'];assert str(arrays['case_ids'][i])==key and parent['output']==r['raw_token']
        for arm,label in r['pred'].items():
            h=sum((labels.count(label)/len(labels) for labels in all_labels[r['id']]),0)/max(1,len(all_labels[r['id']]))
            assert abs(h-r['hit'][arm])<1e-10
        p=np.array(parent['scores']);p=np.exp(p-p.max());p/=p.sum()
        assert np.allclose(p,r['probabilities']['own'],rtol=1e-12,atol=1e-12)
        native_ids.append(key);native_rows.append(i)
        built[key]=dict(h=arrays['head128'][i].tolist(),b36=arrays['gua36'][i].tolist(),b39=arrays['gua39'][i].tolist(),token=q['input_ids'][-1],position=len(q['input_ids'])-1,span=q['span'])
    np.savez_compressed(OUT/'discovery-native.npz',case_ids=np.array(native_ids),**{k:arrays[k][native_rows] for k in ('head128','gua36','gua39')})
    with sqlite3.connect(DB) as con:
        con.executescript('DROP TABLE IF EXISTS cases; DROP TABLE IF EXISTS photos; CREATE TABLE cases(qid TEXT PRIMARY KEY,sense TEXT,noun TEXT,parent TEXT,sibling TEXT,stage TEXT,raw_word TEXT,missing TEXT,replay TEXT); CREATE INDEX by_sense ON cases(sense); CREATE INDEX by_noun ON cases(noun); CREATE TABLE photos(image INTEGER,object INTEGER,sense TEXT,colours TEXT,PRIMARY KEY(image,object));')
        con.executemany('INSERT INTO photos VALUES(?,?,?,?)',((i,o,s,cs) for (i,o),(s,cs) in photo.items()))
        for r in rr:
            k=r['case_id'];q=qs[k];s=r['id'];a=m['available'].get(s,{});pair=pairs.get(s,{});other=next((pair[key] for key in ('a','b') if key in pair and pair[key]!=s),None)
            point=dict(id=k,sense=s,noun=q['noun'],parent=a.get('parent'),definition=a.get('definition'),peer=other,stage=pair.get('stage'),frame=q['frame'],prompt=q['prompt'],missing=r.get('missing'))
            if k in built:
                mate=next(x for x in discovered.values() if x['id']==other and x['frame']==r['frame'])
                point.update(raw=r['raw_token'],other_raw=mate['raw_token'],modal=a['modal'],part=pair['strict'],images=r['photo_images'],objects=r['photo_objects'],mass=r['photo_mass'],pred=r['pred'],hits=r['hit'],p=r['probabilities'],native=built[k],mate=mate['case_id'])
            table.append(point)
            con.execute('INSERT INTO cases VALUES(?,?,?,?,?,?,?,?,?)',(k,s,q['noun'],point['parent'],other,point['stage'],point.get('raw'),point['missing'],str(OUT/'sibling-colour-3d.html')+'#'+k))
        assert con.execute('pragma quick_check').fetchone()[0]=='ok'
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js';payload=dict(rows=table,units=configured['units'],colors=COLORS)
    html=(ROOT/'tests/gpt5/within_class_colour_replay.html').read_text(encoding='utf8').replace('__LIB__',lib.read_text(encoding='utf8')+'</script><script type="text/plain">'+(lib.parent/(lib.name+'.LICENSE.txt')).read_text(encoding='utf8'))
    (OUT/'sibling-colour-3d.html').write_text(html.replace('__DATA__',json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')),encoding='utf8')
    sample=next(r for r in table if r['sense']=='clay.n.01' and r['frame']==0 and 'native' in r);mate=built[sample['mate']]
    save(OUT/'validation.json',dict(questions=len(rr),native=len(built),photos=len(photo),images=len(verified_images),original_sha=file_sha(SOURCE/'native.npz'),snapshot=ar['model_snapshot'],example=sample['id'],peer=sample['mate'],head_127=[sample['native']['h'][127],mate['h'][127]],b39_last=sample['native']['b39'][-1],reserved=next(r['id'] for r in table if r['missing']=='Reserved under frozen gate'),view_sha=file_sha(OUT/'sibling-colour-3d.html')))

if __name__=='__main__':generate()
