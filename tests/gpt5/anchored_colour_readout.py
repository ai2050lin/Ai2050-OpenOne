"""Does the rest of the proposed colour group add information once B36/U6198 is held in both readouts?"""
from collections import Counter,defaultdict
from pathlib import Path
import json
import shutil
import sys
from time import monotonic,sleep
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request
from http.client import IncompleteRead

import numpy as np
from threadpoolctl import threadpool_limits

import fixed_colour_matched_units as parent
from fixed_colour_matched_units import (Client,Center,CENTER,TOKEN_FILE,assert_closed,read,save,file_sha,digest,
    checked_dir,validate_plan,parent_receipt,write_questions)

OUT=parent.OUT.parent/'anchored_colour_readout_v1'
RUN='anchored-colour-readout-v1'
METHOD='anchored-colour-readout.v1'
SCRIPT=Path(__file__).resolve()
QA=parent.HERE.parent/'gpt5_temp/verify_matched_replay_after_render.cjs'
CODE=[SCRIPT,parent.SCRIPT,parent.VIEW,QA]
ANCHOR=6198
RULE=dict(question='Conditional on giving both readouts the identical native B36/U6198 value, do the eleven other frozen units predict the actual first colour better than same-layer activity-matched units?',
    material='Previous publicly sourced, privately archived CoDa Single option-free material only. Keep the exact 282 measured rows; reuse every existing scoring row, opposite-frame training ID list and all exclusions. One frozen secondary format endpoint. No new family, GPU, model run or intervention.',
    readout='At the final input token compare category+length alone, that baseline plus U6198, baseline plus eleven other units, baseline plus all twelve, and baseline plus the same U6198 and eleven matched units. The word baseline in comparative scoring means category+length+U6198. Train-standardized one-hot ridge penalty 1; class order/training IDs and eligibility verbatim from Phase 3747. All four original unanchored readout predictions must reproduce. Report integer gains AND losses and per-colour outcomes; output classes are actual model words.',
    match='Reuse each training-only matching pool from Phase 3748. Keep U6198 itself in its slot on both sides; for all other eleven slots exclude every original candidate. Preserve calipers, seed 3748 and layer-specific roster/panel assignment algorithm; draw 64 sets distinct within each layer. Require 16 alternatives for EACH replaced slot to call full support; limited if nonempty distinct assignment with any slot below 16, otherwise unmatched. No rematching from held answers or post hoc fixing U16269.',
    gate='Nominate only retrospectively if all 98 primary colour rows have full matching support, full candidate strictly exceeds anchored baseline AND the 95th nearest-rank matched panel in both micro and colour-balanced recall, and strictly exceeds the panel median in every one of four split/frame cells. Always show full-support, limited, and all matchable comparisons on identical rows. Secondary format and stratified figures descriptive. Preserve misses, excludes and lack of independent families.',
    cost='Local CPU reuse only. Zero GPU minutes. No model or lockbox access.')


def work():
    location=read(parent.OUT/'run-location.json')
    return Path(read(Path(location['record'])/'review.json')['scratch'])


def search():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    hits={}
    for key,word in [('method',METHOD),('q','U6198'),('q','十一单元'),('q','同层等频等幅'),('q','固定批形'),('q','同层随机')]:
        result=cli.request('/runs?'+urlencode({key:word,'limit':100}))
        hits[word]=dict(total=result['total'],runs=[(r['id'],r['plan']['title'],r['state']) for r in result['items']])
    inputs=('protocol.json','questions.jsonl','matching.json','technical-audit.json','remaining-audit.json','independent-replay-audit.json',
            *(f'{stage}-B{b}.npz' for stage in parent.LIMIT for b in ('36','39')))
    proofs={k:parent_receipt(cli,folder,files) for k,folder,files in [('fields',work(),inputs),
          ('forecast',parent.PARENT,('forecasts.jsonl','case_results.jsonl','protocol.json'))]}
    assert all(v['status']=='current_center_verified' for v in proofs.values())
    assert proofs['fields']['current_receipt_sha256']==read(parent.OUT/'readback.json')['receipt_sha256']
    if not (OUT/'centre-search.json').exists():save(OUT/'centre-search.json',dict(matches=hits,parents=proofs))
    print([(k,v['total']) for k,v in hits.items()],flush=True)


def register():
    cli=Client(CENTER,token_file=TOKEN_FILE)
    assert_closed(Center(CENTER,TOKEN_FILE))
    proof=read(OUT/'centre-search.json')
    assert proof['matches'][METHOD]['total']==0 and not (OUT/'registration.json').exists()
    assert cli.request('/runs?method='+METHOD+'&limit=1')['total']==0
    plan=read(work()/'protocol.json')
    spec=plan['analysis']['selection']
    selection=dict(rules=RULE,units=spec['units'],colors=spec['colors'],anchor=ANCHOR,groups=parent.GROUPS,
        seed=parent.SEED,code={p.name:file_sha(p) for p in CODE},parents=proof['parents'],budget_gpu_seconds=0)
    plan.update(title='固定 B36/U6198 后，其余十一单元的跨物名选色读出',objective=RULE['question'],principle=RULE['readout'],
        hypothesis='Holding U6198 and lexical priors common, eleven proposed units have more incremental colour information than matched alternatives.',
        alternatives='Diffuse final-layer information, category priors and a shared formatting state can also predict the same first word.',
        criteria=RULE['gate'],analysis=plan['analysis']|dict(method_version=METHOD,scoring_sha256=digest(RULE),selection=selection,code_sha256=digest(selection['code'])))
    validate_plan(plan)
    shutil.copyfile(work()/'questions.jsonl',OUT/'questions.jsonl')
    assert file_sha(OUT/'questions.jsonl')==plan['dataset']['questions_file_sha256']
    pre=cli.preflight(plan)
    source=proof['parents']['fields']['run_id']
    assert any(m['run_id']==source and 'same_acquisition_key' in m['reasons'] for m in pre['matches'])
    save(OUT/'protocol.json',plan);save(OUT/'preflight.json',pre)
    reg=cli.start(pre,RUN,'analysis_only','沿用相同答前两层原场，固定两侧 U6198，首次测量其余十一单元相对等幅等频单元的跨问法增益。',source)
    assert reg['plan_sha']==digest(plan)
    save(OUT/'registration.json',reg)
    print('Frozen and registered; GPU budget zero.',flush=True)


def anchored_panels(key,original,fixed):
    slots=original['strata'];pool_sizes={layer:{} for layer in slots}
    for layer,group in slots.items():
        assert [s['unit'] for s in group]==fixed[layer]
        for s in group:
            if layer=='36' and s['unit']==ANCHOR:continue
            assert set(s['pool']).isdisjoint(fixed[layer])
            pool_sizes[layer][s['unit']]=len(s['pool'])
    minimum=min(n for layer in pool_sizes.values() for n in layer.values())
    panels=[]
    for i in range(parent.GROUPS):
        panel={}
        for layer,group in slots.items():
            free=[s for s in group if (layer,s['unit'])!=('36',ANCHOR)]
            rng=np.random.default_rng(int(digest([parent.SEED,key,i,layer])[:16],16))
            chosen=parent.assignment([s['pool'] for s in free],rng)
            if chosen is None:break
            assignment=dict(zip([s['unit'] for s in free],chosen,strict=True))
            if layer=='36':assignment[ANCHOR]=ANCHOR
            panel[layer]=[assignment[s['unit']] for s in group]
            assert len(set(panel[layer]))==len(group)
        if len(panel)!=2:break
        panels.append(panel)
    assert len(panels) in (0,parent.GROUPS)
    return dict(pool_sizes=pool_sizes,minimum=minimum,status='unmatched' if not panels else 'full' if minimum>=16 else 'limited',
        training_ids=original['training_ids'],panels=panels,unique=len({digest(p) for p in panels}))


def row_scores(rows):
    if not rows:return None
    methods=('lexical','anchor','eleven','joint')
    by={}
    for method in methods:
        per=defaultdict(lambda:[0,0]);gain=loss=0
        for r in rows:
            actual=r['actual'];ok=r['predictions'][method]==actual
            anchor_ok=r['predictions']['anchor']==actual;per[actual][0]+=ok;per[actual][1]+=1
            gain+=ok and not anchor_ok;loss+=anchor_ok and not ok
        by[method]=dict(correct=sum(a for a,b in per.values()),balanced=float(np.mean([a/b for a,b in per.values()])),
            by_class=per,gained_over_anchor=gain,lost_against_anchor=loss)
    return dict(n=len(rows),families=len({r['family_id'] for r in rows}),methods=by)


def summary(rows,task):
    scored=[r for r in rows if r['task']==task and 'matched_predictions' in r]
    def panel(subset):
        if not subset:return None
        compare=parent.metrics([r|dict(predictions=dict(baseline=r['predictions']['anchor'],joint=r['predictions']['joint'])) for r in subset])
        return dict(scores=row_scores(subset),matched=compare['control'],by_class=compare['control_class_correct'],
            controls_tie_or_beat_candidate=compare['controls_at_least_fixed'])
    scopes={}
    for scope in ('full','limited','available'):
        subset=[r for r in scored if r['status']==scope or scope=='available' and r['matched_predictions']]
        scopes[scope]=dict(pooled=panel(subset),cells={f'{s}-{f}':panel([r for r in subset if (r['split'],r['frame'])==(s,f)])
            for s in ('validation','test') for f in (0,1)})
    return dict(all_scored=row_scores(scored),support=dict(Counter(r['status'] for r in scored)),scopes=scopes,
        missing=dict(Counter(r['missing'] for r in rows if r['task']==task and 'missing' in r)))


def compute():
    spec=read(OUT/'protocol.json')['analysis']['selection']
    assert digest(read(OUT/'protocol.json'))==read(OUT/'registration.json')['plan_sha']
    assert all(file_sha(p)==spec['code'][p.name] for p in CODE)
    for role,src in [('fields',work()),('forecast',parent.PARENT)]:
        assert all(file_sha(src/k)==v for k,v in spec['parents'][role]['files'].items())
    assert all(read(work()/f'{s}-audit.json')['passed'] for s in parent.LIMIT)
    lines=parent.prior.lines
    qs={r['case_id']:r for r in lines(OUT/'questions.jsonl')};ix,banks=parent.read_fields(work())
    assert set(qs)==set(ix)
    cases={r['case_id']:r for r in lines(parent.PARENT/'case_results.jsonl')}
    rows=lines(parent.PARENT/'forecasts.jsonl');old=read(work()/'matching.json')
    fixed=spec['units'];groups=defaultdict(list)
    for r in rows:
        if 'predictions' in r:groups[(r['task'],tuple(r['training_ids']))].append(r)
    matches={key:anchored_panels(key,v,fixed) for key,v in old.items()}
    views=[];checked=0
    for (task,train_ids),group in groups.items():
        key=digest(train_ids);m=matches[key];offset=len(train_ids)
        assert m['training_ids']==list(train_ids)
        ids=list(train_ids)+[r['case_id'] for r in group];examples=[cases[c] for c in ids]
        for r in group:
            held=cases[r['case_id']]
            assert all(t['split']=='train' and t['frame']!=held['frame'] and t['parent']!=held['parent'] and t['sense']!=held['sense']
                       and t['noun'].casefold()!=held['noun'].casefold() and t['family_id']!=held['family_id'] for t in examples[:offset])
        cats=sorted({r['category'] for r in examples[:offset]})
        base=np.array([[r['n_tokens']]+[int(r['category']==c) for c in cats] for r in examples],dtype=float)
        classes=spec['colors'] if task=='hue' else ['colour','punctuation']
        targets=[r['outputs']['native']['hue'] if task=='hue' else ('colour' if r['outputs']['native']['hue'] else 'punctuation') for r in examples[:offset]]
        labels=np.array([[s==c for c in classes] for s in targets],dtype=float)
        act={l:b[[ix[c] for c in ids]] for l,b in banks.items()}
        a=act['36'][:,fixed['36']];b=act['39'][:,fixed['39']]
        pos=fixed['36'].index(ANCHOR)
        def predict(features):return parent.predict(features,offset,labels,classes)
        values={k:predict(x) for k,x in [('baseline',base),('b36',np.c_[base,a]),('b39',np.c_[base,b]),('joint',np.c_[base,a,b])]}
        for i,r in enumerate(group):
            assert all(values[k][i]==r['predictions'][k] for k in values)
            checked+=len(values)
        values['anchor']=predict(np.c_[base,a[:,pos]])
        values['eleven']=predict(np.c_[base,np.delete(a,pos,axis=1),b])
        controls=[predict(np.c_[base,act['36'][:,p['36']],act['39'][:,p['39']]]) for p in m['panels']]
        for i,r in enumerate(group):
            r['predictions'].update(lexical=values['baseline'][i],anchor=values['anchor'][i],eleven=values['eleven'][i])
            r.update(roster=key,status=m['status'],matched_predictions=[p[i] for p in controls])
            j=ix[r['case_id']];q=qs[r['case_id']]
            def raw(p):return {l:v[j,p[l]].tolist() for l,v in banks.items()}
            views.append(dict(case_id=r['case_id'],prompt=q['prompt'],position=len(q['input_ids'])-1,token_id=q['input_ids'][-1],noun=r['noun'],
                task=task,frame=r['frame'],split=r['split'],actual=r['actual'],prediction=r['predictions']['joint'],anchor=r['predictions']['anchor'],
                eleven=r['predictions']['eleven'],fixed=raw(fixed),roster=key,status=m['status'],controls=[raw(p) for p in m['panels']],guesses=r['matched_predictions']))
    stats={task:summary(rows,task) for task in ('hue','format')}
    full=stats['hue']['scopes']['full'];pool=full['pooled']
    passed=False
    if pool and pool['scores']['n']==98:
        candidates=pool['scores']['methods'];control=pool['matched']
        passed=all(candidates['joint'][k]>max(candidates['anchor'][k],control[k]['p95']) for k in ('correct','balanced')) and all(
            v and v['scores']['methods']['joint']['correct']>v['matched']['correct']['median'] for v in full['cells'].values())
    report=dict(tasks=stats,prior_predictions_reproduced=checked,rosters=len(matches),nominated=bool(passed),gpu_seconds=0,
        independent_families_added=0,native_interventions=0,interpretation='Conditional predictive readout only.')
    write_questions(OUT/'case_results.jsonl',rows);save(OUT/'conclusion.json',report);save(OUT/'panels.json',matches)
    display=dict(rows=views,units=fixed,panels={k:v['panels'] for k,v in matches.items()})
    save(OUT/'selected-raw.json',display)
    view=parent.VIEW.read_text(encoding='utf8').replace('同题选色 · 单元原值对照','固定 B36/U6198 · 其余十一单元选色对照')
    view=view.replace('每个单元均有至少 16 个备选','十一处替换均有至少 16 个备选').replace('候选组预测 ', '十二单元预测 ')
    view=view.replace("+'　匹配组预测 '", "+'　基线加 U6198 预测 '+word(r.anchor)+'　基线加其余十一单元预测 '+word(r.eleven)+'　固定 U6198 的匹配组预测 '")
    lib=parent.REPO/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    view=view.replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8'))
    (OUT/'matched-3d.html').write_text(view.replace('__DATA__',json.dumps(display,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('</','<\\/')),encoding='utf8')
    (OUT/'runtime.log').write_text(f'CPU. Reproduced {checked} prior predictions; {len(views)} conditional forecasts; {len(matches)} training rosters. Held material historically exposed. No GPU.\n',encoding='utf8')
    print('CPU comparison completed; original predictions reproduced:',checked,'nomination:',passed,flush=True)


def archive():
    audit=read(OUT/'browser-recheck.json')
    assert audit['verified'] and audit['forecasts']==212
    files={'protocol.json':'protocol','questions.jsonl':'questions','case_results.jsonl':'case_results','selected-raw.json':'native_field',
        'conclusion.json':'results','runtime.log':'log','matched-3d.html':'derived','panels.json':'reproducibility','centre-search.json':'reproducibility',
        'preflight.json':'reproducibility','registration.json':'reproducibility','browser-recheck.json':'reproducibility'}
    for p in CODE:
        shutil.copyfile(p,OUT/p.name);files[p.name]='script' if p==SCRIPT else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='core') for k,v in files.items()]))
    cli=Client(CENTER,token_file=TOKEN_FILE);center=Center(CENTER,TOKEN_FILE);assert_closed(center)
    receipt=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else cli.submit(RUN,OUT/'archive-files.json','completed',
        '固定 U6198，比较另十一单元与同层等频等幅对照，复用两种问法的原题，报告独立支持度和色词、格式反例。')
    assert receipt==cli.request('/runs/'+RUN+'/receipt?verify=true')
    center.request('/api/test-archive/runs/'+RUN,public=True,expected=401)
    field=next(a for a in receipt['artifacts'] if a['role']=='native_field')
    center.request('/api/test-archive/objects/'+field['sha256'],public=True,expected=401)
    pieces=0;start=monotonic()
    for a in receipt['artifacts']:
        path=OUT/a['name']
        assert path.stat().st_size==a['size'] and file_sha(path)==a['sha256']
        with path.open('rb') as f:
            for k in range(0,a['size'],512*1024):
                expected=f.read(512*1024);end=k+len(expected)-1
                url=CENTER.rstrip('/')+'/api/test-archive/objects/'+a['sha256']
                req=Request(url,headers={**cli.auth,'Range':f'bytes={k}-{end}','Accept-Encoding':'identity'})
                for attempt in range(3):
                    try:
                        with cli.http.open(req,timeout=45) as resp:
                            if resp.status==206:
                                assert resp.headers['Content-Range']==f"bytes {k}-{end}/{a['size']}" and resp.read(len(expected)+1)==expected
                            else:assert resp.status==200 and resp.read(a['size']+1)==path.read_bytes()
                        break
                    except (TimeoutError,URLError,IncompleteRead):
                        if attempt==2:raise
                        sleep(attempt+1)
                pieces+=1
                if pieces%10==0:print('Verified',pieces,'ranges;',round(monotonic()-start,1),'s',flush=True)
    from c022_b28_b38_preflight import check_sealed
    check_sealed(center);center.request('/api/test-archive/runs/c022-goodfire-b28-real-gu-120-v1-independent',expected=404)
    save(OUT/'readback.json',dict(run_id=RUN,receipt_sha256=receipt['receipt_sha256'],all_objects_read_back=True,verified_ranges=pieces,
        objects=[a['name'] for a in receipt['artifacts']],anonymous_status=401,external_participation=False,old_confirmations_and_v3_sealed=True))
    print('Read back',len(receipt['artifacts']),'private objects.',flush=True)


if __name__=='__main__':
    checked_dir(OUT,128<<20,operation='固定 U6198 的选色读出')
    with threadpool_limits(limits=1):
        {'search':search,'register':register,'compute':compute,'archive':archive}[sys.argv[1]]()
