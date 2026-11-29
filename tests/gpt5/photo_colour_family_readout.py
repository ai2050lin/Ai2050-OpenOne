"""Leave one WordNet noun category out when predicting Qwen's native green–gray margin."""
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile
import json
import shutil
import sys

import numpy as np
from within_class_colour import taxonomy, WN_SHA, OUT as WORDNET
from flag_band_sources import ROOT, read, rows, save, file_sha, checked_dir, write_lines, digest, validate_plan, COLORS
from deploy.test_archive_client import Client

D=ROOT/'tests/gpt5/result/photo_colour_native_coverage_v1'
HISTORY=D.parent/'entry_context_v1/history.json'
ENTRY=Path(__file__).resolve()
RULE=dict(object='All 39 photo senses from the historical green and gray native intervention, in both original wordings. These are exposed items. Freeze an audit of transfer across WordNet 3.0 lexicographer files. No new model calls.',
    identity='Join by sense and wording, then require exact prompt, input IDs, native full-vocabulary top token, all eleven pooled colour scores and all 32 retained BF16 activation values across archives. A failure prevents cross-run pooling.',
    prediction='Signed first-position green minus gray pooled logit. Independently per wording leave out an entire noun lexicographer file, both labels included, with one forecast per item per method. Fixed ridge intercept and penalty one, training-only mean/standard deviation per channel, divide features by sqrt(width), no tuning. Compare fixed union of 52 units, one seeded same-width noncandidate group, B29/H14 total 128 channels, its noun-attention mass, input and name length, and training mean. The 32 columns selected using each test label cannot supply blind features. Report family-balanced MAE and ordinary MAE separately. A conditional prediction advantage requires lower family-balanced MAE than all three baselines (mean, length, random) in BOTH frames. Single random draw limits generality.',
    limits='Exploratory secondary analysis of previously exposed objects and nominations, no untouched confirmation. Distinguish readable output scores from source-specific V/O writes and causal mediation. Flag possible semantic ambiguity from exact singular lemma match, keep gloss and all original answers.',
    seed=271129, threshold='No recalibration, new ablations or inference of causal edges.')
WHY='同一39个物类首次按词典语义大类整体留出，用同一组52个单元在所有物名上预测绿灰分差，与随机单元、头输出及词长基线逐题比较。'


def parents():
    h=read(HISTORY)
    assert h['hits'][1]['total']==0
    p=h['parents']
    return p,ROOT/p['native']['work'],ROOT/p['dose']['work']


def prepare(token):
    checked_dir(D,60*2**20,operation='无色卡照片原值跨语义类复核')
    pp,src,dose=parents()
    for key,folder,names in [('native',src,['heldout-native.npz','questions.jsonl','case_results.jsonl','protocol.json','frozen-candidates.json']),
                             ('dose',dose,['historical-native.npz','questions.jsonl','case_results.jsonl'])]:
        for n in names:assert file_sha(folder/n)==pp[key]['artifacts'][n]
    assert file_sha(WORDNET/'wordnet.zip')==WN_SHA
    p=read(src/'protocol.json')|dict(title='无色卡物名：跨语义类预测末层绿灰选词分差',objective=RULE['object'],hypothesis=RULE['prediction'],principle=RULE['identity'],criteria=RULE['prediction'],alternatives=RULE['limits'],entrypoint_sha256=file_sha(ENTRY),
        analysis=dict(method_version='photo-colour-native-coverage.v1',code_sha256=file_sha(ENTRY),scoring_sha256=digest(RULE),selection=RULE|dict(history=file_sha(HISTORY),wordnet=WN_SHA,taxonomy_code=file_sha(Path(__file__).with_name('within_class_colour.py')),parents=[pp[k]['receipt'] for k in ('native','dose')]),required_artifact_roles=['questions','case_results','results','native_field']))
    validate_plan(p);cl=Client(token_file=token);pf=cl.preflight(p);save(D/'protocol.json',p);save(D/'preflight.json',pf)
    assert any(x['run_id']==pp['native']['run'] and x['suggestion']=='reuse_acquisition' for x in pf['matches'])
    rid='photo-noun-families-'+digest(p)[:19]
    save(D/'registration.json',cl.start(pf,rid,'analysis_only',WHY,pp['native']['run']));print(rid,flush=True)


def ridge(x,y,tr,te):
    if x.shape[1]==0:return np.full(te.sum(),y[tr].mean())
    mean=x[tr].mean(0);std=x[tr].std(0);std[std==0]=1
    v=(x-mean)/std/np.sqrt(x.shape[1]);train=v[tr]
    coef=np.linalg.solve(train@train.T+np.eye(tr.sum()),y[tr]-y[tr].mean())
    return y[tr].mean()+v[te]@train.T@coef


def analyse():
    p=read(D/'protocol.json'); assert file_sha(ENTRY)==p['entrypoint_sha256'] and file_sha(WORDNET/'wordnet.zip')==WN_SHA
    assert read(D/'registration.json')['state']=='running' and file_sha(HISTORY)==p['analysis']['selection']['history']
    pp,src,other=parents()
    a,b=[np.load(w/n,allow_pickle=False) for w,n in [(src,'heldout-native.npz'),(other,'historical-native.npz')]]
    ids=a['ids'].tolist();assert len(ids)==len(set(ids))==len(b['ids'])==78
    ix={s:i for i,s in enumerate(b['ids'].tolist())}
    srcq={q['case_id']:q for q in rows(src/'questions.jsonl')};srcr={r['case_id']:r for r in rows(src/'case_results.jsonl')}
    otherq={(q['family_id'],q['frame']):q for q in rows(other/'questions.jsonl') if q['case_id'] in ix}
    otherr={r['case_id']:r for r in rows(other/'case_results.jsonl') if r['case_id'] in ix}
    cand=read(src/'frozen-candidates.json');assert all(cand[k]['head']==[29,14] for k in ('green','gray'))
    union=sorted(set(cand['green']['units'])|set(cand['gray']['units']));assert len(union)==52
    full=(b['a'].astype(np.uint32)<<16).view(np.float32);random=np.random.default_rng(RULE['seed']).choice(sorted(set(range(full.shape[1]))-set(union)),len(union),replace=False)
    index,syn,_,_=taxonomy();lemma=defaultdict(set)
    for key,off in index.items():lemma[key.rsplit('.n.',1)[0]].add(off)
    with ZipFile(WORDNET/'wordnet.zip') as z:
        lex={s.split()[0]:int(s.split()[1]) for s in z.read('wordnet/data.noun').decode('ascii').splitlines() if s and not s.startswith(' ')}
        (D/'wordnet-license.txt').write_bytes(z.read('wordnet/LICENSE'))
    names='Tops act animal artifact attribute body cognition communication event feeling food group location motive object person phenomenon plant possession process quantity relation shape state substance time'.split()
    records=[];reorder=[];a_mass=[];lengths=[]
    for i,cid in enumerate(ids):
        q=srcq[cid];r=srcr[cid];o=otherq[q['family_id'],q['frame']];j=ix[o['case_id']];s=otherr[o['case_id']]
        assert q['input_ids']==o['input_ids'] and q['prompt']==o['prompt']==r['input']==s['input'] and r['top'][0]==s['top']
        assert np.array_equal(r['scores'][0],s['arms']['native']['scores']) and np.array_equal(a['gua'][i,:,2],full[j,cand[q['expected']]['units']])
        reorder.append(j)
        att=a['attention'][i];pad=len(att)-len(q['input_ids']);assert pad>=0 and np.all(att[:pad]==0) and np.isclose(att.sum(),1)
        mass=float(att[np.asarray(q['span'])+pad].sum());a_mass.append(mass);lengths.append([len(q['input_ids']),len(q['span']),len(q['noun'])])
        sense=q['family_id'];off=index[sense];cat=names[lex[off]-3];noun=q['noun'].lower().replace(' ','_');ls=lemma[noun]
        record=dict(case_id=cid,paired=o['case_id'],name=q['noun'],sense=sense,category=cat,gloss=syn[off][2],frame=q['frame'],prompt=q['prompt'],input_ids=q['input_ids'],object_tokens=q['span'],top=r['output'],top_id=s['top'],
            expected=q['expected'],reference=q['label'],margin=r['scores'][0][COLORS.index('green')]-r['scores'][0][COLORS.index('gray')],noun_mass=mass,
            lemma_check='multiple senses' if off in ls and len(ls)>1 else 'exact single lemma' if off in ls else 'no exact lemma-to-sense match',
            wordnet_exact_count=len(ls),dose_matched=s['matched'],restored=s['restored'],native_group_logit_effect=s['contrasts']['Own-D-opposite'],forecasts={})
        records.append(record)
    x={'mean':np.empty((len(ids),0)),'length':lengths,'random52':full[reorder][:,random],'B39':full[reorder][:,union],
       'B29H14':a['head128'],'noun_attention':np.asarray(a_mass)[:,None]}
    y=np.array([r['margin'] for r in records]);groups=np.array([r['category'] for r in records]);frames=np.array([r['frame'] for r in records]);tables={}
    for fr in (0,1):
        mask=frames==fr;assert mask.sum()==39;tables[fr]={}
        for method,values in x.items():
            pred=np.full(len(ids),np.nan)
            for group in set(groups[mask]):
                te=mask&(groups==group);tr=mask&~te;pred[te]=ridge(np.asarray(values,dtype=float),y,tr,te)
            err=np.abs(pred-y);by={g:float(err[mask&(groups==g)].mean()) for g in sorted(set(groups[mask]))}
            tables[fr][method]=dict(mae=float(err[mask].mean()),family_mae=float(np.mean(list(by.values()))),by=by)
            for j in np.where(mask)[0]:records[j]['forecasts'][method]=float(pred[j])
    passes=all(t['B39']['family_mae']<min(t[k]['family_mae'] for k in ('mean','length','random52')) for t in tables.values())
    np.savez_compressed(D/'replay-native.npz',ids=ids,units=union,random_units=random,activations=x['B39'],random_activations=x['random52'],head128=x['B29H14'],attention=a['attention'])
    a.close();b.close()
    write_lines(D/'case_results.jsonl',records);shutil.copyfile(src/'questions.jsonl',D/'questions.jsonl')
    assert file_sha(D/'questions.jsonl')==p['dataset']['questions_file_sha256']
    save(D/'conclusion.json',dict(run=read(D/'registration.json')['id'],parents=[pp[k]['run'] for k in ('native','dose')],count=len(ids),categories=dict(Counter(r['category'] for r in records if r['frame']==0)),lemma=dict(Counter(r['lemma_check'] for r in records if r['frame']==0)),unit_ids=union,random_units=random.tolist(),table=tables,pass_both=passes,matched=sum(r['dose_matched'] for r in records),restored=sum(r['restored'] for r in records)))
    print('Verified',len(ids),'inputs, scores and archived activations. Passed both:',passes,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare(sys.argv[2])
    elif sys.argv[1]=='analyse':analyse()
