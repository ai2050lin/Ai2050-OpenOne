"""Validate raw question/model identities and chronological forecasts and upload reviewed files."""
from collections import Counter
import base64
import gzip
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
from produce_state_sources import OUT
from produce_state_index import build as index,DB,read,rows
from produce_state_replay import build as replay
from deploy.test_archive_client import Client,save
from deploy.storage_policy import checked_dir
from shared.dist_protocol.test_archive import file_sha

def external(w):
    from real_object_color_material import COLORS
    from cgn_produce_colours import observations,sheets
    catalog=read(OUT/'cgn-sources.json')
    for crop_name,meta in catalog.items():
        books=meta['files']; maps=[]
        for stage in ('early','late'):
            info=books[stage];assert file_sha(OUT/info['file'])==info['sha256']
            values,_,experiments=observations(sheets(OUT/info['file']));maps.append((values,experiments))
        for eid in maps[0][1].keys()&maps[1][1].keys():assert maps[0][1][eid]['year']==maps[1][1][eid]['year']
        frozen=read(OUT/'source-summary.json')['crops'][crop_name]
        assert len(maps[0][0].keys()&maps[1][0].keys())==frozen['paired_cells']
    c=sqlite3.connect(':memory:')
    c.execute('CREATE TABLE obs(crop TEXT,acc TEXT,e TEXT,y INTEGER,a TEXT,b TEXT)')
    qs=rows(w/'questions.jsonl');rs=rows(w/'case_results.jsonl')
    c.executemany('INSERT INTO obs VALUES(?,?,?,?,?,?)',[(q['crop'],q['id'],q['experiment'],q['year'],q['early']['colour'],q['late']['colour']) for q in qs])
    c.execute('CREATE INDEX by_crop_year ON obs(crop,y)');c.execute('CREATE INDEX by_acc ON obs(crop,acc,y)')
    def count(where,args):return Counter(dict(c.execute('SELECT b,count(*) FROM obs WHERE '+where+' GROUP BY b',args)))
    n=0
    for r in rs:
        args=(r['crop'],r['year'],r['id'])
        past=count('crop=? AND y<? AND acc!=?',args)
        if r.get('missing'):assert past.total()<10;continue
        con=count('crop=? AND y<? AND acc!=? AND a=?',args+(r['early'],));ident=count('crop=? AND y<? AND acc=?',args)
        assert dict(past)==r['past_prior'] and dict(con)==r['past_conditional'] and dict(ident)==r['past_accession']
        def best(h):return sorted(COLORS,key=lambda k:(-h[k],COLORS.index(k)))[0]
        b0=best(past);b1=best(con) if con else b0
        b2=min(COLORS,key=lambda k:(-ident[k],-con[k],COLORS.index(k))) if ident else b1
        assert [b0,b1,b2]==[r[k] for k in ('crop_only','early_crop','accession')];n+=1
    assert n==read(w/'conclusion.json')['predicted']
    c.close();return n

def build(w,ew):
    import produce_state_colour as exp
    from transformers import AutoTokenizer
    checked_dir(OUT,256*2**20,operation='果色全层三维、索引与同题核验')
    summary=read(w/'conclusion.json');assert summary['state']=='completed'
    qmap={q['case_id']:q for q in rows(w/'questions.jsonl')};rs={r['case_id']:r for r in rows(w/'case_results.jsonl')}
    assert qmap.keys()==rs.keys() and len(rs)==summary['prepared']
    loc,groups=replay(w);index(w,ew,loc)
    tok=AutoTokenizer.from_pretrained(exp.B.MODEL,local_files_only=True);eos=read(Path(exp.B.MODEL)/'generation_config.json')['eos_token_id']
    eos={eos} if isinstance(eos,int) else set(eos)
    measured=[];visible=0;count_full=0;browser_cases={}
    generic=(w/'object-source-3d.html').read_text(encoding='utf8')
    before="'参考 '+r.expected+";assert generic.count(before)==1
    (w/'all-prompts-reviewed.html').write_text(generic.replace(before,"'参考 '+(r.expected??'无')+"),encoding='utf8')
    generic=json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>',generic,re.S)[1])
    views={r['id']:r for r in generic['rows']};units=generic['units']
    paired=(w/'paired-state-3d.html').read_text(encoding='utf8')
    paired=json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>',paired,re.S)[1])
    pair={row['id']:row for group in paired['groups'] for row in group['rows']}
    for k,q in qmap.items():
        r=rs[k];v=views[k];tokens=q['input_ids']
        assert tok.encode(q['actual_input'],add_special_tokens=False)==tokens and v['p']==len(tokens)-1 and v['token']==tokens[-1] and v['input']==q['prompt']
        assert v['text']==r.get('output') and v['ids']==r.get('generated_ids')
        if k in loc:
            assert r['generated_ids'][0]==r['first_token_id'] and r['eos']==(r['generated_ids'][-1] in eos)
            assert tok.decode(r['generated_ids'][:-1] if r['eos'] else r['generated_ids'],skip_special_tokens=False)==r['output']
            measured.append(r)
        else:assert v['field'] is None and v['missing']==r['missing'] and r['missing']
        if q['task']=='paired':
            p=pair[k];assert p['file']==(list(loc[k]) if k in loc else None) and p['token']==v['token'] and p['position']==v['p']
            assert p['input']==q['prompt'] and p['object_tokens']==q['entity_tokens'] and p['state_tokens']==q['state_tokens'] and not set(q['entity_tokens'])&set(q['state_tokens'])
            assert k in loc or (p['array'] is None and p['miss']==r['missing'])
    for path in sorted(w.glob('*-B39.npz')):
        with np.load(path,allow_pickle=False) as z:
            ids=list(map(str,z['ids']))
            for n in ('post','y'):assert z[n].shape==(len(ids),5120) and z[n].dtype==np.uint16
            actual=[z[name] for name in ('g','u','a')]
            for i,k in enumerate(ids):
                vals=[(a[i].astype('<u4')<<16).view('<f4') for a in actual]
                for j,tag in enumerate('gua'):assert np.array_equal(vals[j][units],views[k]['field'][tag]);visible+=len(units)
                if k not in pair:continue
                assert gzip.decompress(base64.b64decode(pair[k]['array']))==np.stack([a[i] for a in actual]).astype('<u2').tobytes()
                count_full+=3*17408
                q=qmap[k]
                if q['obj'] in ('CALPEAR:Bartlett','CALPEAR:Bosc') and q['frame']==0:
                    browser_cases[q['obj']+'/'+str(q['state'])]={str(u):[float(v[u]) for v in vals] for u in (5556,17407)}
    for name,ref in summary['gates'].items():
        stage,group=name.split('/')
        assert exp.score(measured,stage,group,qmap,read(OUT/'baselines.json'))==ref
    assert len(measured)==len(loc)==summary['measured']
    save(OUT/'verification.json',dict(predicted_external_sql=external(ew),prepared=len(rs),measured=len(loc),unopened=len(rs)-len(loc),replay_pairs=len(groups),
         decoded_every_answer=True,full_matched_visible_scalars=count_full,group_matched_scalars=visible,browser_expected=browser_cases,full_width=17408,index_sha256=file_sha(DB)))

def submit(w,ew,token):
    client=Client(token_file=token);v=read(OUT/'verification.json');browser=read(OUT/'paired-browser.json')
    assert browser['total']==v['replay_pairs'] and not browser['errors']
    for field in (0,1,2):
        for k,stage in (('early',0),('late',1)):
            assert v['browser_expected']['CALPEAR:Bartlett/'+str(stage)]['17407'][field]==browser['native'][str(field)][k]
            if field==2:assert v['browser_expected']['CALPEAR:Bartlett/'+str(stage)]['5556'][2]==browser['full'][k]
    reps={}
    for label,path in [('historical',ew),('qwen',w)]:
        rid=read(path/'conclusion.json')['run'];ack=client.request('/runs/'+rid+'/receipt?verify=true')
        assert ack['readback_verified'] and not ack['missing_core_roles']
        if label=='qwen':
            files=read(w/'archive-files.json')
            additions=[(w/'paired-state-3d.html','paired-state-3d.html','derived'),(w/'all-prompts-reviewed.html','all-prompts-reviewed.html','derived'),(DB,'produce-state.sqlite3','derived'),
               (OUT/'calibration-provenance.json','calibration-provenance.json','reproducibility'),
               (OUT/'果实成熟状态与颜色-研究结果.md','produce-state-report.md','derived'),(OUT/'verification.json','native-verification.json','reproducibility'),
               (OUT/'paired-browser.json','paired-browser.json','reproducibility'),(OUT/'browser-check.json','browser-check.json','reproducibility'),
               (ROOT/'tests/gpt5/produce_state_index.py','produce_state_index.py','script'),(ROOT/'tests/gpt5/produce_state_replay.py','produce_state_replay.py','script'),
               (ROOT/'tests/gpt5/build_object_colour_index.py','build_object_colour_index.py','script'),(Path(__file__),'verify-produce-state.py','reproducibility'),
               (OUT/'prior-trials/readback.json','cross-year-readback.json','reproducibility'),(ew/'conclusion.json','cross-year-results.json','results')]
            for orig,dest,role in additions:
                if dest=='produce-state-report.md':
                    body=orig.read_text(encoding='utf8').replace('../routine-work/'+w.name+'/','').replace('../routine-work/'+ew.name+'/conclusion.json','cross-year-results.json')
                    (w/dest).write_text(body,encoding='utf8')
                elif orig.resolve()!=(w/dest).resolve():shutil.copyfile(orig,w/dest)
                files['files'].append(dict(path=dest,role=role,retention='important'))
            save(w/'review-files.json',files)
            expected={f['path']:file_sha(w/f['path']) for f in files['files'] if f['retention']!='scratch'}
            published={a['name']:a['sha256'] for a in ack['artifacts']}
            if published!=expected:
                assert published.keys()<=expected.keys() and all(expected[k]==v for k,v in published.items())
                client.submit(rid,w/'review-files.json','completed','真实品种同部位两阶段：完整自然生成、逐年外部预测、整层两阶段3D和反例。',ack['manifest_sha256'])
            ack=client.request('/runs/'+rid+'/receipt?verify=true')
            assert {a['name']:a['sha256'] for a in ack['artifacts']}==expected
        assert ack['readback_verified'] and not ack['missing_core_roles']
        for i,a in enumerate(ack['artifacts'],1):
            with client.http.open(Request(client.base+'/api/test-archive/objects/'+a['sha256'],headers=client.auth),timeout=180) as stream:
                assert hashlib.file_digest(stream,'sha256').hexdigest()==a['sha256']==file_sha(path/a['name'])
            print('verified',label,i,'/',len(ack['artifacts']),a['name'],flush=True)
        reps[label]=dict(run=rid,sha=ack['receipt_sha256'],items=len(ack['artifacts']),evidence=ack['evidence_status'],missing=ack['missing_core_roles'])
        if label=='historical':save(OUT/'prior-trials/readback.json',reps[label])
    save(OUT/'closeout.json',reps)

if __name__=='__main__':
    w,ew=[Path(p).resolve(strict=True) for p in sys.argv[2:4]]
    if sys.argv[1]=='build':build(w,ew)
    elif sys.argv[1]=='submit':submit(w,ew,sys.argv[4])
