"""Separate the test wording and training wording on the same previously observed objects."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import shutil
import sys
import numpy as np
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits
from urllib.parse import urlencode

import anchored_colour_readout as last
from anchored_colour_readout import parent,Client,Center,CENTER,TOKEN_FILE,assert_closed,read,save,file_sha,digest,checked_dir,validate_plan,parent_receipt,write_questions

ROOT=parent.REPO
OUT=last.OUT.parent/'paired_colour_transfer_v1'
RUN='paired-colour-transfer-v1'
METHOD='paired-colour-transfer.v1'
SCRIPT=Path(__file__).resolve()
QA=last.QA
CODE=(SCRIPT,last.SCRIPT,parent.SCRIPT,parent.VIEW,QA)
RULE=dict(question='Does the first wording retain a predictive advantage after equating held object identity and training object identity, and is the difference on the training or evaluation side?',
    material='Phase 3749 scored actual-hue cases only. Pair by exact family ID across its two existing prompts; retain both, report singly available or missing. First replay frozen old predictions on this paired subset. Separate same actual hue vs changed actual hue and original validation/test. No new independent material or model call.',
    crossover='For each held pair intersect the two old admissible TRAIN FAMILY-ID sets, retaining each aligned original wording once. Preserve held exclusion on noun, family, first WordNet sense and direct parent. Require >=16 distinct training objects and >=2 observed colour classes in each wording. For the same held pair and one training wording fit once, score both held wordings. Cross both training wordings with both test wordings. Actual model output is the label for that wording, including train disagreements. Predeclare a diagnostic restricted to training objects giving the same hue in both frames and the same-hue held subgroup for testing a pure wording account. Same sample minimum; retain missing.',
    probes='Reuse ridge penalty 1, training standardization, class order and previous lexical, anchor, eleven and full-twelve feature sets. Compare full to anchor+lexical on identical held trials. No label-derived test features. Count train support for every observed test hue even when zero.',
    matching='Hold B36/U6198 in both candidate and controls. For each other slot select units eligible separately on BOTH training frames (per-frame RMS ratio 0.8..1.2, absolute frequency difference <=0.10 for abs(A)>=1; same layer, original units excluded). Use the intersection pool; the same 64 deterministic panels for every cell in that training roster. Fully matched only with >=16 alternatives per replaced slot, limited if distinct assignment possible otherwise unavailable. No relaxing after scores.',
    gate='Descriptive fixed-family crossover. For the predeclared primary same-actual-hue held pairs in the identical-train-hue experiment, sum over both training wordings, per object, the difference between (joint correct minus anchor correct) under test wording 0 vs 1. Claim retrospective evidence of an evaluation-wording advantage only with >=16 paired families, strictly positive mean difference separately under each training wording, and two-sided exact sign test on nonzero object differences p<0.05. Report zero ties. Training wording comparison is descriptive with test wording held constant. Separately require full common-panel support on every primary pair, joint micro and observed-colour balanced recall above the control 95th nearest rank under both training frames for eval wording 0 to call matched superiority. No independent generalisation or causal nomination.',
    cost='0 GPU minutes. CPU evaluation of existing approved open raw fields only. Original confirmation and two v3 lockboxes sealed.')


def inputs():
    return {'fields':(last.work(),('protocol.json','questions.jsonl',*(f'{s}-B{b}.npz' for s in parent.LIMIT for b in ('36','39')))),
            'original':(parent.PARENT,('case_results.jsonl',)),
            'prior':(last.OUT,('protocol.json','case_results.jsonl','conclusion.json','questions.jsonl','panels.json'))}


def search():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    hits={}
    for key,word in [('method',METHOD),('q','固定 B36/U6198'),('q','训练物体'),('q','同一物名'),('q','交叉问法'),('q','选色读出')]:
        page=cli.request('/runs?'+urlencode({key:word,'limit':100}))
        hits[word]=dict(total=page['total'],runs=[(r['id'],r['plan']['title'],r['state']) for r in page['items']])
    proofs={k:parent_receipt(cli,folder,names) for k,(folder,names) in inputs().items()}
    assert all(v['status']=='current_center_verified' for v in proofs.values())
    assert proofs['prior']['current_receipt_sha256']==read(last.OUT/'readback.json')['receipt_sha256']
    if not (OUT/'centre-search.json').exists():save(OUT/'centre-search.json',dict(matches=hits,parents=proofs))
    print([(w,v['total']) for w,v in hits.items()],flush=True)


def register():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    proof=read(OUT/'centre-search.json')
    assert proof['matches'][METHOD]['total']==0 and cli.request('/runs?method='+METHOD+'&limit=1')['total']==0
    plan=read(last.OUT/'protocol.json');old=plan['analysis']['selection']
    spec=dict(rules=RULE,parents=proof['parents'],budget_gpu_seconds=0,units=old['units'],colors=old['colors'],seed=parent.SEED,
        groups=parent.GROUPS,code={p.name:file_sha(p) for p in CODE})
    plan.update(title='同一批物体上交叉训练问法和评估问法的选色读出',objective=RULE['question'],principle=RULE['crossover'],
        hypothesis='The first test wording preserves extra colour information even when training wording, training family, actual colour and evaluated objects are controlled.',
        alternatives='Membership, actual colour or wordings on the training side could account for the earlier asymmetry.',
        criteria=RULE['gate'],analysis=plan['analysis']|dict(method_version=METHOD,scoring_sha256=digest(RULE),selection=spec,code_sha256=digest(spec['code'])))
    validate_plan(plan);shutil.copyfile(last.OUT/'questions.jsonl',OUT/'questions.jsonl')
    assert file_sha(OUT/'questions.jsonl')==plan['dataset']['questions_file_sha256']
    pre=cli.preflight(plan);source=proof['parents']['fields']['run_id']
    assert any(m['run_id']==source and 'same_acquisition_key' in m['reasons'] for m in pre['matches'])
    save(OUT/'protocol.json',plan);save(OUT/'preflight.json',pre)
    reg=cli.start(pre,RUN,'analysis_only','两种问法同物配对并交叉训练与评估，在相同训练物体和色词下检验之前的问法差异。',source)
    assert reg['plan_sha']==digest(plan);save(OUT/'registration.json',reg)
    print('Registered frozen CPU comparison.',flush=True)


def common_panels(train,ix,banks,fixed):
    key=digest(train);slots={};all_pools={}
    for layer,bank in banks.items():
        allowed=np.ones(bank.shape[1],dtype=bool);allowed[fixed[layer]]=False
        possible={u:allowed.copy() for u in fixed[layer]}
        for ids in train:
            x=bank[[ix[c] for c in ids]].astype(np.float64)
            rms=np.sqrt((x*x).mean(0));freq=(np.abs(x)>=1).mean(0)
            for u in possible:
                possible[u]&=(rms>=.8*rms[u])&(rms<=1.2*rms[u])&(np.abs(freq-freq[u])<=.1)
        slots[layer]=[dict(unit=u,pool=np.flatnonzero(v).tolist()) for u,v in possible.items()]
        all_pools[layer]={u:np.flatnonzero(v).tolist() for u,v in possible.items() if (layer,u)!=('36',last.ANCHOR)}
    m=last.anchored_panels(key,dict(strata=slots,training_ids=train),fixed)
    m['pools']=all_pools
    return m


def cell(rows):
    if not rows:return None
    result=last.row_scores(rows)
    comparable=[r for r in rows if r['matched_predictions']]
    if comparable:
        scores=parent.metrics([r|dict(predictions={'joint':r['predictions']['joint'],'baseline':r['predictions']['anchor']}) for r in comparable])
        result['matched']=dict(n=len(comparable),control=scores['control'],joint=scores['fixed'],ties_or_beats=scores['controls_at_least_fixed'])
    else:result['matched']=None
    result.update(support=dict(Counter(r['status'] for r in rows)),unsupported_actual=sum(r['actual'] not in r['train_classes'] for r in rows))
    return result


def cross_summary(rows):
    cells={f'{t}-{e}':cell([r for r in rows if (r['train_frame'],r['frame'])==(t,e)]) for t in (0,1) for e in (0,1)}
    groups=defaultdict(dict)
    for r in rows:
        p=r['predictions'];groups[r['family_id']][r['train_frame'],r['frame']]=int(p['joint']==r['actual'])-int(p['anchor']==r['actual'])
    assert all(len(g)==4 for g in groups.values())
    eval_delta=[sum(g[t,0]-g[t,1] for t in (0,1)) for g in groups.values()]
    training_delta=[sum(g[0,e]-g[1,e] for e in (0,1)) for g in groups.values()]
    def counts(diff):
        signs=Counter(int(np.sign(d)) for d in diff);discord=signs[1]+signs[-1]
        return dict(positive=signs[1],negative=signs[-1],tie=signs[0],sum=sum(diff),
            p=float(binomtest(signs[1],discord,.5).pvalue) if discord else 1.)
    each=[sum(g[t,0]-g[t,1] for g in groups.values()) for t in (0,1)]
    tests=counts(eval_delta)
    word_gate=len(groups)>=16 and all(d>0 for d in each) and tests['p']<.05
    full=bool(groups) and all(r['status']=='full' for r in rows)
    def beats(c):
        d=c and c['matched']
        return d and all(d['joint'][k]>d['control'][k]['p95'] for k in ('micro','balanced'))
    return dict(families=len(groups),cells=cells,evaluation_wording_effect=tests,sum_evaluation_effect_by_training_wording=each,
        training_wording_effect=counts(training_delta),word_gate=bool(word_gate),control_gate=bool(full and all(beats(cells[f'{t}-0']) for t in (0,1))))


def predict_cases(train,tests,m,key,mode,cases,banks,ix,colors,fixed):
    rows=[]
    for t,train_ids in enumerate(train):
        ids=train_ids+[r['case_id'] for r in tests];n=len(train_ids)
        x={l:v[[ix[k] for k in ids]] for l,v in banks.items()};examples=[cases[k] for k in ids]
        cats=sorted({r['category'] for r in examples[:n]})
        base=np.array([[r['n_tokens'],*[int(r['category']==c) for c in cats]] for r in examples],float)
        tgt=[r['outputs']['native']['hue'] for r in examples[:n]]
        y=np.array([[s==c for c in colors] for s in tgt],float)
        a=x['36'][:,fixed['36']];b=x['39'][:,fixed['39']];i=fixed['36'].index(last.ANCHOR)
        def fit(X):return parent.predict(X,n,y,colors)
        guesses={name:fit(X) for name,X in [('lexical',base),('anchor',np.c_[base,a[:,i]]),
            ('eleven',np.c_[base,np.delete(a,i,axis=1),b]),('joint',np.c_[base,a,b])]}
        controls=[fit(np.c_[base,x['36'][:,p['36']],x['39'][:,p['39']]]) for p in m['panels']]
        for j,r in enumerate(tests):
            q=cases[r['case_id']]
            assert all(p['split']=='train' and p['frame']==t and p['parent'] and p['parent']!=q['parent'] and p['sense']!=q['sense']
                and p['noun'].casefold()!=q['noun'].casefold() and p['family_id']!=q['family_id'] for p in examples[:n])
            rows.append({k:r[k] for k in ('case_id','noun','family_id','actual','split','frame','task','paired_outcome')}|dict(
                mode=mode,train_frame=t,roster=key,status=m['status'],train_n=n,train_classes_count=dict(Counter(tgt)),
                train_classes=sorted(set(tgt)),predictions={k:v[j] for k,v in guesses.items()},matched_predictions=[v[j] for v in controls]))
    return rows


def compute():
    plan=read(OUT/'protocol.json');spec=plan['analysis']['selection']
    assert digest(plan)==read(OUT/'registration.json')['plan_sha'] and all(file_sha(p)==spec['code'][p.name] for p in CODE)
    for k,(folder,_) in inputs().items():
        assert all(file_sha(folder/name)==sha for name,sha in spec['parents'][k]['files'].items())
    lines=parent.prior.lines;fixed=spec['units']
    ix,banks=parent.read_fields(last.work())
    cases={r['case_id']:r for r in lines(parent.PARENT/'case_results.jsonl')}
    qs={r['case_id']:r for r in lines(OUT/'questions.jsonl')}
    prior=[r for r in lines(last.OUT/'case_results.jsonl') if r['task']=='hue']
    families=defaultdict(dict);excluded=[]
    for r in prior:
        if 'predictions' in r:families[r['family_id']][r['frame']]=r
        else:excluded.append(dict(case_id=r['case_id'],family_id=r['family_id'],frame=r['frame'],reason=r['missing']))
    pairs=[];todo=defaultdict(list);rosters={};panels={};rows=[]
    for fam,by in families.items():
        if len(by)!=2:
            r=next(iter(by.values()));excluded.append(dict(case_id=r['case_id'],family_id=fam,frame=r['frame'],reason='other wording outside scored hue set'));continue
        twins=[by[0],by[1]];assert twins[0]['split']==twins[1]['split'] and twins[0]['noun']==twins[1]['noun']
        outcome='same' if twins[0]['actual']==twins[1]['actual'] else 'changed'
        for r in twins:r['paired_outcome']=outcome
        pairs.extend(twins)
        train=[{cases[c]['family_id']:c for c in by[1-t]['training_ids']} for t in (0,1)]
        common=sorted(train[0].keys()&train[1].keys())
        for mode in ('common','same_train_hue'):
            families_fit=[f for f in common if mode=='common' or cases[train[0][f]]['outputs']['native']['hue']==cases[train[1][f]]['outputs']['native']['hue']]
            ids=[[lookup[f] for f in families_fit] for lookup in train]
            if len(families_fit)<16 or any(len({cases[c]['outputs']['native']['hue'] for c in part})<2 for part in ids):
                excluded.append(dict(family_id=fam,mode=mode,reason='training eligibility gate',common_train_n=len(families_fit)));continue
            key=digest(ids);rosters[key]=ids;todo[mode,key].extend(twins)
    assert len(pairs)==84 and len({r['family_id'] for r in pairs})==42
    for (mode,key),tests in todo.items():
        train=rosters[key]
        if key not in panels:panels[key]=common_panels(train,ix,banks,fixed)
        rows.extend(predict_cases(train,tests,panels[key],key,mode,cases,banks,ix,spec['colors'],fixed))
    oldstats={label:{str(e):cell([r for r in pairs if r['frame']==e and (label=='all' or r['paired_outcome']==label)]) for e in (0,1)} for label in ('all','same','changed')}
    stats={}
    for mode in ('common','same_train_hue'):
        eligible=[r for r in rows if r['mode']==mode]
        stats[mode]={s:cross_summary([r for r in eligible if s=='all' or r['paired_outcome']==s]) for s in ('all','same','changed')}
    main=stats['same_train_hue']['same']
    by_split={s:cross_summary([r for r in rows if r['mode']=='same_train_hue' and r['paired_outcome']=='same' and r['split']==s]) for s in ('validation','test')}
    save(OUT/'conclusion.json',dict(old_paired=oldstats,crossover=stats,primary_by_split=by_split,primary_word_gate=main['word_gate'],
        primary_control_gate=main['control_gate'],families=42,rosters=len(panels),predictions=len(rows),gpu_seconds=0,
        original_pairs_by_outcome=dict(Counter(r['paired_outcome'] for r in pairs if r['frame']==0)),new_independent_families=0))
    save(OUT/'exclusions.json',excluded);write_questions(OUT/'previous-paired.jsonl',pairs)
    write_questions(OUT/'case_results.jsonl',rows);save(OUT/'panels.json',panels)
    views=[]
    for r in rows:
        q=qs[r['case_id']];j=ix[r['case_id']];p=r['predictions']
        def raw(units):return {l:v[j,units[l]].tolist() for l,v in banks.items()}
        mode='共同训练物体' if r['mode']=='common' else '共同训练物体且同首色'
        views.append(dict(case_id=q['case_id'],prompt=q['prompt'],position=len(q['input_ids'])-1,token_id=q['input_ids'][-1],noun=r['noun'],
            task=r['mode']+str(r['train_frame']),split=r['split'],frame=r['frame'],condition=mode+' · 训练问法 '+str(r['train_frame']+1),actual=r['actual'],
            prediction=p['joint'],anchor=p['anchor'],roster=r['roster'],status=r['status'],train_n=r['train_n'],fixed=raw(fixed),
            controls=[raw(a) for a in panels[r['roster']]['panels']],guesses=r['matched_predictions']))
    display=dict(rows=views,units=fixed,panels={k:v['panels'] for k,v in panels.items()})
    save(OUT/'selected-raw.json',display)
    html=parent.VIEW.read_text(encoding='utf8').replace('同题选色 · 单元原值对照','同一物体 · 训练与评估问法交叉')
    html=html.replace("(r.task==='hue'?'预测色词':'预测格式')","r.condition").replace("+'　匹配组预测 '","+'　基线加 U6198 预测 '+word(r.anchor)+'　匹配组预测 '")
    html=html.replace('每个单元均有至少 16 个备选','十一处均有至少 16 个两式共同备选').replace('部分单元备选不足 16 个','部分单元两式共同备选不足 16 个')
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    html=html.replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8'))
    (OUT/'matched-3d.html').write_text(html.replace('__DATA__',json.dumps(display,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')),encoding='utf8')
    (OUT/'runtime.log').write_text(f'CPU, no new inference. 42 held objects, {len(rows)} crossover predictions, {len(panels)} training rosters.\n',encoding='utf8')
    print('Computed',len(rows),'forecasts on 42 paired objects; gates:',main['word_gate'],main['control_gate'],flush=True)


def archive():
    audit=read(OUT/'browser-recheck.json')
    assert audit['verified'] and audit['forecasts']==read(OUT/'conclusion.json')['predictions']
    files={'protocol.json':'protocol','questions.jsonl':'questions','case_results.jsonl':'case_results','selected-raw.json':'native_field',
        'conclusion.json':'results','runtime.log':'log','matched-3d.html':'derived','panels.json':'reproducibility','centre-search.json':'reproducibility',
        'preflight.json':'reproducibility','registration.json':'reproducibility','browser-recheck.json':'reproducibility',
        'exclusions.json':'case_results','previous-paired.jsonl':'case_results'}
    for p in CODE:
        shutil.copyfile(p,OUT/p.name);files[p.name]='script' if p==SCRIPT else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in files.items()]))
    cli=Client(CENTER,token_file=TOKEN_FILE);center=Center(CENTER,TOKEN_FILE);assert_closed(center)
    receipt=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').is_file() else cli.submit(RUN,OUT/'archive-files.json','completed',
        '相同评估和训练物体，比较两种训练和评估问法的四格实际色词读出，保留不匹配和反例。')
    assert receipt==cli.request('/runs/'+RUN+'/receipt?verify=true')
    center.request('/api/test-archive/runs/'+RUN,public=True,expected=401)
    raw=next(a for a in receipt['artifacts'] if a['role']=='native_field')
    center.request('/api/test-archive/objects/'+raw['sha256'],public=True,expected=401)
    from urllib.request import Request
    from urllib.error import URLError
    from http.client import IncompleteRead
    chunks=0
    for a in receipt['artifacts']:
        path=OUT/a['name'];assert file_sha(path)==a['sha256'] and path.stat().st_size==a['size']
        with path.open('rb') as f:
            for k in range(0,a['size'],512*1024):
                expected=f.read(512*1024);end=k+len(expected)-1
                req=Request(CENTER.rstrip('/')+'/api/test-archive/objects/'+a['sha256'],headers={**cli.auth,'Range':f'bytes={k}-{end}','Accept-Encoding':'identity'})
                for attempt in range(3):
                    try:
                        with cli.http.open(req,timeout=45) as resp:
                            if resp.status==206:assert resp.headers['Content-Range']==f"bytes {k}-{end}/{a['size']}" and resp.read(len(expected)+1)==expected
                            else:assert resp.status==200 and resp.read(a['size']+1)==path.read_bytes()
                        break
                    except (TimeoutError,URLError,IncompleteRead):
                        if attempt==2:raise
                chunks+=1
                if chunks%10==0:print('Verified byte ranges:',chunks,flush=True)
    from c022_b28_b38_preflight import check_sealed
    check_sealed(center);center.request('/api/test-archive/runs/c022-goodfire-b28-real-gu-120-v1-independent',expected=404)
    save(OUT/'readback.json',dict(run_id=RUN,receipt_sha256=receipt['receipt_sha256'],objects=[a['name'] for a in receipt['artifacts']],
        verified_ranges=chunks,all_objects_read_back=True,anonymous_status=401,old_confirmations_and_v3_sealed=True,external_participation=False))
    print('Verified all',len(receipt['artifacts']),'private objects.',flush=True)


if __name__=='__main__':
    checked_dir(OUT,192<<20,operation='同物交叉问法的选色读出')
    with threadpool_limits(limits=1):
        {'search':search,'register':register,'compute':compute,'archive':archive}[sys.argv[1]]()
