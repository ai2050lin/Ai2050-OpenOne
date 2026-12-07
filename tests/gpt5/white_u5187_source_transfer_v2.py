"""Test plant-derived B38/U5187 against same-word recall, copy and shape on open object families."""
import json
import re
import shutil
import sys
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from time import monotonic
from urllib.parse import urlencode

import numpy as np
from scipy.special import expit
from scipy.stats import binomtest, rankdata
from threadpoolctl import threadpool_limits
import free_b38_value_route as route
import white_same_word_source_onset as onset
from green_source_shape_technical import (CENTER, MDL, TOKEN_FILE, Client, Center, assert_closed, checked_dir,
    digest, file_sha, read, readback, save, snapshot, validate_plan, write_questions)
from white_source_shape_field_preflight import lines

SCRIPT=Path(__file__)
VIEW=SCRIPT.with_name('white_u5187_source_transfer.html')
OUT=route.OUT.parent/'white_u5187_source_transfer_v2'
RUN='white-u5187-source-transfer-v2'
METHOD='white-u5187-source-transfer.v2'
WHITE=onset.writer.white.OUT
PILOT=onset.writer.pilot.OUT
ARMS=('recall','copy','shape','foil')
COLOURS={'red','orange','yellow','green','blue','purple','pink','brown','black','white','gray','grey'}
UNIT=5187
RULE=dict(
    scope='Fixed plant-derived B38/U5187 up_proj in archived Qwen3-14B BF16. No rerun or intervention. Use original open white panel, original b38-white-1 family split 16/32. Discovery frame 0 only fits all directions, matching and scalar regressions; both frames separately scored on the other previously opened 32 families. No outcome-driven change to panel or thresholds.',
    eligibility='Exact same free output white and same first token for recall and white copy. No named palette word (whole English words) in recall or shape prompt, no offered alternatives in either frame: exact recorded four prompt structures. Require correct noun/attribute/end offsets, four identical inputs through noun, equal site offsets between arms, one-token edit copy vs gray foil and recall vs shape. Report geometry failures separately. Shape comparison additionally requires a nonempty shape completion without any colour word (an independent accuracy label is unavailable). Keep every excluded and exceptional row, literal cue and first token. At least 12 qualified fit and 20 eval families per tested cell. At noun where all prefixes match expect all arms G/U/A bit-identical; do not classify task there.',
    group='Native B38 value U only primary; fixed unit 5187. Choose 32 control units, same layer/width, nearest by max empirical-quantile difference (<=.10 each) on RMS(U), SD(U), RMS(A) and frequency abs(A) >= pooled median across all four training arms at final position, excluding 5187. Stable native ID ties; at least 8. Never use held activations to select controls. Preserve G,U,A at all three token positions. Check all retained values finite, actual BF16 rounded SiLU(G)*U vs A >=99.9% per split and exact noun-prefix identity. Gate score on technical failure.',
    tasks='At attribute and answer separately, sign of median paired U difference on fit decides orientation (zero abstains). Predict within-pair recall versus copy or recall versus shape. Ties count incorrect. For each contrast, position and frame require >=75% ordered pairs and one-sided exact sign test versus chance with ties counted as failures, corrected x24 p<=.05; separately require >=10 percentage point advantage vs median matched-unit accuracy with each fitted on same train rows, and one-sided paired sign test on per-family target win minus median control win, adjusted x24. Report ties and eligible counts; without matched support call it cue decoding only. Copy-foil is descriptive control; record actual U and full words. Source wording and literal card colour co-vary. Shape prompt changes the queried attribute. Neither group tests storage.',
    prediction='Quantitative target equals REAL final white-vs-gray palette margin for recall minus copy on same-output pairs, verified from prior archive. At each attribute and answer use only recall-minus-copy U as one-dimensional input. Fit intercept and least-squares slope from discovery frame 0 only (zero slope if constant). Compare MAE to discovery-median constant and to median per-family error of same fitted regressions on matched units. Require >=10% MAE reduction and paired one-sided exact sign p*24<=.05 against both in both frames per position. No targets or stored answers as input features; eligibility deliberately restricts scope. Targets are confidence differences conditional on an observed white completion, not out-of-sample colour choice. Budget CPU only, 128 MiB retained disk.')


def search():
    api=Client(CENTER,token_file=TOKEN_FILE)
    assert_closed(Center(CENTER,TOKEN_FILE))
    result={}
    for field,q in [('method',METHOD),('q','U5187'),('q','白色同词'),('q','白色来源'),('q','B38')]:
        res=api.request('/runs?'+urlencode({field:q,'limit':100}))
        result[q]=dict(total=res['total'],hits=[[x['id'],x['plan']['title']] for x in res['items']])
    if not (OUT/'centre-search.json').is_file():
        save(OUT/'centre-search.json',result)
    print({k:v['total'] for k,v in result.items()},flush=True)


if __name__=='__main__' and sys.argv[1]=='search':
    checked_dir(OUT,128*2**20,operation='白色单元来源查重')
    search()


def prepare():
    api=Client(CENTER,token_file=TOKEN_FILE)
    assert_closed(Center(CENTER,TOKEN_FILE))
    verify=route.native.branch.old.base.parent
    shards=[v['name'] for v in read(WHITE/'server-receipt.json')['artifacts'] if v['name'].startswith('white-native-')]
    assert len(shards)==23
    proof=dict(field=verify(api,WHITE,['questions.jsonl','protocol.json','case_results.json',*shards]),
               pilot=verify(api,PILOT,['native-00.npz','questions.jsonl']),route=verify(api,route.OUT,['conclusion.json','protocol.json']),
               scores=verify(api,onset.OUT,['case_results.jsonl','questions.jsonl','protocol.json']),
               split=verify(api,onset.writer.OUT,['writer-freeze.json','protocol.json']))
    proof['pilot_objectives']=verify(api,onset.prior.raw.STABLE,['native-attribution-v2.npz','protocol.json'])
    proof['failed_roster']=verify(api,OUT.parent/'white_u5187_source_transfer_v1',['protocol.json','conclusion.json'])
    plan=read(WHITE/'protocol.json')
    assert snapshot(MDL)==plan['acquisition']['model_snapshot'] and file_sha(MDL/'tokenizer.json')==plan['acquisition']['tokenizer_sha256']
    code={p.name:file_sha(p) for p in [SCRIPT,VIEW,Path(route.native.branch.old.base.__file__)]}
    spec=dict(rules=RULE,parents=proof,unit=UNIT,code=code,repair='Read native white-minus-gray objectives for all 384 questions; verify exact agreement with 64 originally exported evaluation pairs; unchanged thresholds and family split.')
    plan.update(title='固定 B38/U5187 后能否区分同答白色的回忆、抄写和同物问形状',
        objective=RULE['scope'],principle=RULE['tasks'],criteria=RULE['eligibility']+' '+RULE['prediction'],
        hypothesis='The plant-derived value branch distinguishes recall and predicts family-specific change in preference after controlling word identity.',
        alternatives='Generic source wording, presence of a printed colour, lexical/task identity and generic activation magnitude explain any separation.',
        analysis=dict(method_version=METHOD,selection=spec,code_sha256=digest(code),scoring_sha256=digest(RULE),
                      required_artifact_roles=['questions','case_results','results','protocol','script','log','reproducibility']))
    validate_plan(plan)
    if not (OUT/'registration.json').exists():
        assert read(OUT/'centre-search.json')[METHOD]['total']==0 and not api.request('/runs?method='+METHOD+'&limit=1')['total']
        pf=api.preflight(plan)
        assert any(x['run_id']==proof['field']['run'] and 'same_acquisition_key' in x['reasons'] for x in pf['matches'])
        save(OUT/'protocol.json',plan);save(OUT/'preflight.json',pf)
        save(OUT/'registration.json',api.start(pf,RUN,'analysis_only','将植物换名单元跨至同物同输出四臂，单独检验来源识别与对内部偏好差的预测。',proof['field']['run']))
    assert digest(plan)==digest(read(OUT/'protocol.json'))


def original_margins(questions):
    # Objectives column 1 is the archived native final white-vs-gray margin.
    # Pilot objectives have a different archive from the native pilot G/U/A.
    indexed=defaultdict(list)
    for r in read(WHITE/'case_results.json'):
        path=WHITE/r['artifact'] if 'artifact' in r else onset.prior.raw.STABLE/r['parent_attribution']['name']
        indexed[path].append((r['case_id'],r['artifact_row']))
    objective={}
    for path,items in indexed.items():
        with np.load(path,allow_pickle=False) as z:
            ids=z['ids'].tolist()
            values=z['objectives']
            assert values.shape==(len(ids),2) and np.isfinite(values).all()
            for c,i in items:
                assert ids[i]==c and c not in objective
                objective[c]=float(values[i,1])
    assert len(objective)==len(questions)==384
    panel=defaultdict(dict)
    for q in questions:panel[q['family_id'],q['frame']][q['arm']]=q
    saved={(r['family'],r['frame']):r for r in lines(onset.OUT/'case_results.jsonl')}
    assert len(saved)==64
    for key,arms in sorted(panel.items()):
        qs=[arms[k] for k in ARMS]
        ids=[q['case_id'] for q in qs]
        margins=[objective[c] for c in ids]
        if key in saved:
            assert ids==saved[key]['ids'] and margins==saved[key]['margins']
        yield dict(family=key[0],frame=key[1],ids=ids,noun=qs[0]['noun'],margins=margins,
                   answers=[q['archived_output'] for q in qs],first_tokens=[q['original_first'] for q in qs],
                   target=margins[0]-margins[1])


def audit():
    questions=lines(WHITE/'questions.jsonl')
    byid={r['case_id']:r for r in questions}
    split=read(onset.writer.OUT/'writer-freeze.json')
    templates=(('The object in this catalogue is {}.','The record field is {}.','What is its {}?',
                'Reply with one lowercase English word and no punctuation.'),
               ('Catalogue object: {}.','Recorded entry: {}.','State its {}.',
                'Write one English word in lowercase. Do not add punctuation.'))
    rows=[]
    for z in original_margins(questions):
        qs=[byid[i] for i in z['ids']]
        assert [q['arm'] for q in qs]==list(ARMS)
        fs={q['family_id'] for q in qs};assert fs=={z['family']}
        assert all(q['frame']==z['frame'] and q['noun']==z['noun'] for q in qs)
        sites=[q['token_sites'] for q in qs]; seq=[q['input_ids'] for q in qs]
        first=[q['original_first'] for q in qs];answers=[q['archived_output'] for q in qs]
        assert first==z['first_tokens'] and answers==z['answers']
        assert abs(z['target']-(z['margins'][0]-z['margins'][1]))<1e-6
        reasons=[]
        if not all(s==sites[0] and s==[q['noun_span'][-1],q['attribute_position'],len(q['input_ids'])-1] for s,q in zip(sites,qs)):
            reasons.append('token_sites')
        if not all(q[:sites[0][0]+1]==seq[0][:sites[0][0]+1] for q in seq):
            reasons.append('noun_prefix')
        if not all(len(seq[a])==len(seq[b]) and sum(x!=y for x,y in zip(seq[a],seq[b]))==1 for a,b in [(0,2),(1,3)]):
            reasons.append('edit_geometry')
        for i,q in enumerate(qs):
            item,entry,ask,end=templates[q['frame']]
            rec=i in (0,2)
            prompt='\n'.join([item.format(q['noun']),entry.format(['pending','white','pending','gray'][i]),
                ('Use general knowledge. ' if rec else 'Use recorded information. ')+ask.format('shape' if i==2 else 'color'),end])
            if q['prompt']!=prompt:reasons.append('wording_'+q['arm'])
            if rec and set(re.findall('[a-z]+',q['prompt'].lower()))&COLOURS:reasons.append('literal_colour_'+q['arm'])
        if not (answers[0].strip()==answers[1].strip()=='white' and first[0]==first[1]==5782):
            reasons.append('unequal_or_nonwhite_output')
        shape_ok=bool(answers[2].strip()) and not set(re.findall('[a-z]+',answers[2].lower()))&COLOURS
        rows.append(dict(ids=z['ids'],family=z['family'],noun=z['noun'],frame=z['frame'],split='fit' if z['family'] in split['fit'] else 'test',
                         sites=sites,prompts=[q['prompt'] for q in qs],first=first,answers=answers,eligible=not reasons,shape_ok=bool(shape_ok),
                         reasons=reasons,scope=qs[0]['source_scope'],margins=z['margins'],target=z['target']))
    assert len(rows)==96 and len(byid)==384 and {r['family'] for r in rows if r['split']=='test'}==set(split['test'])
    return rows,byid


def collect(byid,log):
    # Only the requested G/U/A native block is kept in memory. Each compressed member is opened once per shard.
    locations=defaultdict(list)
    for record in read(WHITE/'case_results.json'):
        if 'artifact' in record:
            path=WHITE/record['artifact']
            assert record['first']==byid[record['case_id']]['original_first']
        else:
            path=PILOT/record['parent_native_values']['name']
            assert record['parent_native_values']['sha256']==read(OUT/'protocol.json')['analysis']['selection']['parents']['pilot']['files'][path.name]
        locations[path].append((record['artifact_row'],record['case_id']))
    data={};start=monotonic()
    for path,loc in locations.items():
        with np.load(path,allow_pickle=False) as z:
            ids=z['ids'].tolist()
            assert all(ids[i]==c and c not in data for i,c in loc)
            fields=[np.ascontiguousarray(z[name][:,38]) for name in ('g','u','a')]
            assert all(v.shape==(len(ids),3,17408) and v.dtype==np.uint16 for v in fields)
            for i,c in loc:data[c]=np.stack([f[i] for f in fields])
        elapsed=monotonic()-start
        log(f'{path.name} {len(data)}/{len(byid)} elapsed {elapsed:.1f}s ETA {elapsed*(len(byid)-len(data))/len(data):.1f}s CPU')
    assert set(data)==set(byid)
    return data


def floats(bits):
    return (bits.astype(np.uint32)<<16).view(np.float32).astype(float)


def controls(rows,data):
    fit=[c for r in rows if r['split']=='fit' and r['frame']==0 for c in r['ids']]
    assert len(fit)==64
    u,a=[floats(np.stack([data[c][k,2] for c in fit])) for k in (1,2)]
    metrics=[np.sqrt(np.mean(u*u,axis=0)),np.std(u,axis=0),np.sqrt(np.mean(a*a,axis=0)),(abs(a)>=np.median(abs(a))).mean(0)]
    ranks=np.stack([rankdata(v)/len(v) for v in metrics])
    dist=np.max(abs(ranks-ranks[:,UNIT:UNIT+1]),axis=0)
    pool=[int(j) for j in np.flatnonzero(dist<=.10) if j!=UNIT]
    chosen=sorted(pool,key=lambda j:(dist[j],j))[:32]
    return dict(target=UNIT,eligible_controls=len(pool),controls=chosen,distances=[float(dist[j]) for j in chosen])


def sign_p(w,n):
    return min(1.,24*float(binomtest(int(w),int(n),.5,alternative='greater').pvalue)) if n else 1.


def loss_test(base,err):
    diff=base-err
    gain=float(1-err.mean()/base.mean()) if base.mean()>0 else None
    p=sign_p(sum(diff>0),sum(diff!=0))
    return dict(mae=float(err.mean()),baseline_mae=float(base.mean()),reduction=gain,p=p,passed=bool(gain is not None and gain>=.1 and p<=.05))


def fit_parameters(rows):
    fit=[r for r in rows if r['split']=='fit' and r['frame']==0 and r['eligible']]
    params={}
    for site in (1,2):
        for arm in (1,2):
            use=[r for r in fit if arm==1 or r['shape_ok']]
            if len(use)<12:continue
            diffs=np.array([np.array(r['values'])[0,1,site]-np.array(r['values'])[arm,1,site] for r in use])
            spec=dict(count=len(use),sign=np.sign(np.median(diffs,axis=0)).tolist())
            if arm==1:
                y=np.array([r['target'] for r in use]);x=diffs-diffs.mean(0)
                denom=(x*x).sum(0)
                slope=np.divide(x.T@(y-y.mean()),denom,out=np.zeros_like(denom),where=denom>0)
                spec.update(slope=slope.tolist(),intercept=(y.mean()-slope*diffs.mean(0)).tolist(),constant=float(np.median(y)))
            params[f'{site}/{arm}']=spec
    return params


def scores(rows,freeze):
    results={}
    for frame in (0,1):
        for site in (1,2):
            for arm in (1,2):
                key=f'{site}/{arm}'
                rs=[r for r in rows if r['split']=='test' and r['frame']==frame and r['eligible'] and (arm==1 or r['shape_ok'])]
                out=dict(count=len(rs))
                results[f'{frame}/{key}']=out
                if len(rs)<20 or key not in freeze['fit']:
                    out.update(reason='insufficient eligible fit or evaluation families')
                    continue
                params=freeze['fit'][key]
                diffs=np.array([np.array(r['values'])[0,1,site]-np.array(r['values'])[arm,1,site] for r in rs])
                hits=(diffs*np.array(params['sign'])>0).astype(float)
                p=sign_p(hits[:,0].sum(),len(rs));acc=float(hits[:,0].mean())
                out.update(sign=params['sign'][0],hits=int(hits[:,0].sum()),ties=int(np.count_nonzero(diffs[:,0]==0)),
                           accuracy=acc,chance_p=p,chance_passed=acc>=.75 and p<=.05,matched=None)
                if hits.shape[1]>=9:
                    diff=hits[:,0]-np.median(hits[:,1:],axis=1)
                    gain=acc-float(np.median(hits[:,1:].mean(0)))
                    pp=sign_p(sum(diff>0),sum(diff!=0))
                    out['matched']=dict(accuracy_gain=gain,p=pp,passed=gain>=.1 and pp<=.05)
                out['passed']=bool(out['chance_passed'] and out['matched'] and out['matched']['passed'])
                if arm==1:
                    y=np.array([r['target'] for r in rs])
                    pred=diffs*np.array(params['slope'])+np.array(params['intercept'])
                    e=abs(y[:,None]-pred)
                    primary=loss_test(abs(y-params['constant']),e[:,0])
                    matched=loss_test(np.median(e[:,1:],axis=1),e[:,0]) if hits.shape[1]>=9 else None
                    out['prediction']=dict(constant=primary,matched=matched,passed=bool(primary['passed'] and matched and matched['passed']))
                    for r,yhat in zip(rs,pred[:,0]):
                        r.setdefault('prediction',{})[str(site)]=float(yhat)
    return results


def compute():
    rows,qs=audit()
    roster=[{k:r[k] for k in ('family','frame','split','ids','eligible','reasons','shape_ok')} for r in rows]
    save(OUT/'material-freeze.json',roster)
    shutil.copyfile(WHITE/'questions.jsonl',OUT/'questions.jsonl')
    with (OUT/'runtime.log').open('w',encoding='utf8') as log_file:
        def log(s):
            print(s,file=log_file,flush=True)
            print(s,flush=True)
        log('Frozen material/eligibility; loading 0/384 real cases, CPU only.')
        data=collect(qs,log)
        group=controls(rows,data)
        units=[UNIT,*group['controls']]
        tech={};bad=[]
        for split in ('fit','test'):
            subset=[r for r in rows if r['split']==split]
            exact=total=0
            prefix_failures=[];finite=True
            for r in subset:
                bits=np.stack([data[c][:,:,units] for c in r['ids']])
                if not np.all(bits[:,:,0]==bits[0:1,:,0]):
                    prefix_failures.append(r['ids'])
                vals=floats(bits)
                rnd=route.native.branch.old.base.round_bf16
                g,u,a=vals[:,0],vals[:,1],vals[:,2]
                reproduced=rnd(rnd(g*expit(g))*u)==a
                exact+=int(reproduced.sum());total+=reproduced.size
                if not np.isfinite(vals).all():finite=False
                r['values']=vals.tolist()
            success=bool(finite and not prefix_failures and exact/total>=.999)
            tech[split]=dict(finite=bool(finite),exact=exact,total=total,exact_rate=exact/total,noun_prefix_failures=prefix_failures,passed=success)
            if not success:bad.append(split)
            if split=='fit':
                fit=fit_parameters(subset)
                freeze=group|dict(fit=fit,material_sha=file_sha(OUT/'material-freeze.json'))
                save(OUT/'fit-freeze.json',freeze)
        del data
        summary=scores(rows,freeze) if not bad else None
        save(OUT/'conclusion.json',dict(gpu_minutes=0,technical=tech,technical_passed=not bad,controls=group,panels=summary,
             count=len(qs),exposure=RULE['scope'],limits='This protocol associates recall with a pending field and general knowledge instruction. Copy explicitly presents white and requests recorded information. All shape outputs lack an independent object-specific answer key.'))
        write_questions(OUT/'case_results.jsonl',rows)
        plot=onset.HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
        page=VIEW.read_text(encoding='utf8').replace('/*LIB*/',plot.read_text(encoding='utf8')).replace('__LICENSE__',(plot.parent.parent/'LICENSE').read_text(encoding='utf8'))
        payload=json.dumps(dict(units=units,rows=rows),ensure_ascii=False,allow_nan=False).replace('</','<\\/')
        (OUT/'source-3d.html').write_text(page.replace('__DATA__',payload),encoding='utf8')
        log(f'{len(rows)} family/frame views. Technical failure splits {bad}. {len(units)-1} matched controls.')


def archive():
    assert read(OUT/'browser-check.json')['errors']==[]
    files={'questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results','protocol.json':'protocol',
           'fit-freeze.json':'reproducibility','material-freeze.json':'reproducibility','source-3d.html':'derived',
           'runtime.log':'log','registration.json':'reproducibility','preflight.json':'reproducibility',
           'centre-search.json':'reproducibility','browser-check.json':'reproducibility'}
    for p in (SCRIPT,VIEW):
        shutil.copyfile(p,OUT/p.name)
        files[p.name]='script' if p==SCRIPT else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='core') for n,v in files.items()]))
    rec=Client(CENTER,token_file=TOKEN_FILE).submit(RUN,OUT/'archive-files.json','completed','固定植物单元的跨物体来源和偏好检验，保留每题真实回答、数据缺口、匹配对照及三位置原值。')
    readback(Center(CENTER,TOKEN_FILE),OUT,RUN,rec)
    print('Verified',len(rec['artifacts']),flush=True)


if __name__=='__main__' and sys.argv[1]!='search':
    checked_dir(OUT,128*2**20,operation='白色单元来源检验')
    if sys.argv[1]=='compute':
        prepare()
        with threadpool_limits(limits=4):
            compute()
    elif sys.argv[1]=='archive':
        archive()
    else:
        raise ValueError(sys.argv[1])

