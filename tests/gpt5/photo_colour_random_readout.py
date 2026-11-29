"""Compare transfer of native margins and measured common-dose effects against random unit sets."""
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode
import shutil,sys
import numpy as np
from photo_colour_family_readout import D as BASE,ROOT,parents,read,rows,save,write_lines,file_sha,checked_dir,validate_plan,digest,ridge,Client

D=BASE.parent/'photo_colour_random_readout_v1';ENTRY=Path(__file__).resolve();METHOD='photo-colour-random-causal-readout.v1.1'
WHY='同一剂量合格原题上用128组固定随机单元，与绿灰候选同时预测自然选词及两组等幅干预的净选色差；复用已有78道原题的全宽原值，不新增模型运行。'
RULE=dict(population='Freeze 78 old inputs, use only dose-matched AND restored rows for ALL forecasts. Same source, no retuning or new GPU calls. Existing regularized readout as in parent, per frame leave one whole WordNet lexicographer file out, macro-category MAE. Common-dose amplitudes and source question identity must reproduce the archived parent. Non-independent old sample, finite randomization is descriptive.',
    targets='M = native green minus gray score. E = (M after gray_only minus M after green_only) minus (M after gray_only/control minus M after green_only/control). Signed contrast of four actual interventions on the SAME item. Use raw pooled scores, never target-colour-adjusted D. Only fit on other noun groups.',
    groups='Single fixed union of 52 B39 activations, 128 draws of 52 distinct other B39 units from all 17356 noncandidate indices without replacement WITHIN draws, NumPy PCG64 seed 2026112701. Reuse groups across items, targets and frames; output every group, draw and error. A random group is never intervened on in this analysis. Baselines intercept and original family length features. Additionally for E only, native green-gray margin, precomputed common dose budget, and both together. Raw baseline M is disallowed for predicting M.',
    gate='For each target independently, B39 must beat at least 122 of 128 controls in EACH frame on macro MAE, and beat all simple baselines for that target in both frames. Compare random-group ranks for each target. Do not infer localization, necessity, unique storage or why a particular group encodes the information. Report nonmatched rows and all sign errors.',seed=2026112701,draws=128)

def register(token):
    checked_dir(D,80*2**20,operation='跨类预测的随机参照分布与实测干预')
    cl=Client(token_file=token);base=read(BASE/'closeout.json');par,_,dose=parents()
    failed=D/'registration-metadata-v1'
    if not (failed/'verified.json').exists():
        from concurrent.futures import ThreadPoolExecutor
        sys.path.insert(0,str(ROOT/'tests/gpt5_temp'))
        from readback_produce_state import verify
        reason='首次运行在计算任何预测前因父文件缺 run 字段停止。改从正式回执读取 run_id；保留相同冻结分组、随机种子、指标和阈值。'
        assert file_sha(failed/'test.py')==read(failed/'protocol.json')['entrypoint_sha256']
        save(failed/'output.log',dict(error='KeyError: run at parent identity check before scoring',reason=reason))
        save(failed/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='important') for n,r in [('output.log','log'),('test.py','script'),('protocol.json','protocol'),('history.json','reproducibility'),('registration.json','reproducibility'),('preflight.json','reproducibility')]]))
        ack=cl.submit(read(failed/'registration.json')['id'],failed/'archive-files.json','failed',reason)
        with ThreadPoolExecutor(max_workers=3) as workers:proof=list(workers.map(lambda a:verify(cl,failed,a),ack['artifacts']))
        assert ack['readback_verified'] and proof==[a['sha256'] for a in ack['artifacts']];save(failed/'verified.json',dict(id=ack['run_id'],receipt=ack['receipt_sha256'],files=len(proof),missing=ack['missing_core_roles']))
    hits=[]
    for k,v in [('method',METHOD),('method','photo-colour-native-coverage.v1'),('q','随机单元'),('q','共同剂量')]:
        s=cl.request('/runs?'+urlencode({k:v,'limit':20}));hits.append(dict(key=k,value=v,total=s['total'],results=[{j:r.get(j) for j in ('id','title','state','reason')} for r in s['items']]))
    assert hits[0]['total']==0 and any(r['id']==base['run'] for r in hits[1]['results'])
    refs={}
    for rid,w,receipt,files in [(base['run'],BASE,base['receipt'],['case_results.jsonl','replay-native.npz','conclusion.json']),
           (par['dose']['run'],dose,par['dose']['receipt'],['case_results.jsonl','historical-native.npz','protocol.json','questions.jsonl'])]:
        ack=cl.request('/runs/'+rid+'/receipt?verify=true');assert ack['receipt_sha256']==receipt and ack['readback_verified']
        sh={r['name']:r['sha256'] for r in ack['artifacts']};refs[rid]={k:file_sha(w/k) for k in files};assert all(sh[k]==v for k,v in refs[rid].items())
    save(D/'history.json',dict(queries=hits,parents=refs));p=read(dose/'protocol.json')|dict(title='同层随机单元能否预报自然选词与等幅干预的净效应',objective=WHY,hypothesis=RULE['gate'],criteria=RULE['gate'],principle=RULE['targets'],alternatives=RULE['population'],entrypoint_sha256=file_sha(ENTRY),
        analysis=dict(method_version=METHOD,code_sha256=file_sha(ENTRY),scoring_sha256=digest(RULE),selection=RULE|dict(refs=refs,helper=file_sha(Path(__file__).with_name('photo_colour_family_readout.py'))),required_artifact_roles=['questions','case_results','results','native_field']))
    validate_plan(p);fp=cl.preflight(p);save(D/'protocol.json',p);save(D/'preflight.json',fp);rid='photo-random-effects-'+digest(p)[:19]
    assert any(x['run_id']==par['dose']['run'] and x['suggestion']=='reuse_acquisition' for x in fp['matches'])
    save(D/'registration.json',cl.start(fp,rid,'analysis_only',WHY,par['dose']['run']));print(rid,flush=True)

def analyse():
    p=read(D/'protocol.json');assert file_sha(ENTRY)==p['entrypoint_sha256'] and read(D/'registration.json')['state']=='running'
    _,_,dose=parents();rs=rows(BASE/'case_results.jsonl');all_arms={r['case_id']:r for r in rows(dose/'case_results.jsonl') if r.get('arms')}
    pc=read(BASE/'closeout.json');old_id=read(dose/'server-receipt.json')['run_id']
    for d,rid in [(BASE,pc['run']),(dose,old_id)]:
        assert all(file_sha(d/n)==h for n,h in p['analysis']['selection']['refs'][rid].items())
    with np.load(dose/'historical-native.npz',allow_pickle=False) as z:
        indices={k:i for i,k in enumerate(z['ids'].tolist())}
        all_a=(z['a'].astype(np.uint32)<<16).view(np.float32)[[indices[r['paired']] for r in rs]]
    with np.load(BASE/'replay-native.npz',allow_pickle=False) as z:
        assert z['ids'].tolist()==[r['case_id'] for r in rs];units=z['units'];assert np.array_equal(all_a[:,units],z['activations'])
    eligible=np.asarray([x['dose_matched'] and x['restored'] for x in rs]);assert eligible.sum()==72
    for r in rs:
        arm=all_arms[r['paired']];assert arm['input']==r['prompt'] and arm['matched']==r['dose_matched']
        def margin(k):vals=arm['arms'][k]['scores'];return vals[4]-vals[3]
        assert margin('native')==r['margin']
        r['effect']=(margin('gray_only')-margin('green_only'))-(margin('gray_only/control')-margin('green_only/control'))
        r['budget']=arm['budget'];r['target_forecasts']={}
    groups=np.array([r['category'] for r in rs]);frs=np.array([r['frame'] for r in rs])
    ms=np.array([r['margin'] for r in rs]);effects=np.array([r['effect'] for r in rs]);budget=np.array([r['budget'] for r in rs]);lens=np.array([[len(r['input_ids']),len(r['object_tokens']),len(r['name'])] for r in rs])
    pool=np.setdiff1d(np.arange(all_a.shape[1]),units);rng=np.random.default_rng(RULE['seed']);draws=np.stack([rng.choice(pool,52,replace=False) for _ in range(128)])
    stats={};metrics={};npreds=np.full((2,128,len(rs)),np.nan)
    for target,y in [('margin',ms),('effect',effects)]:
        stats[target]={}
        for fr in (0,1):
            mask=eligible&(frs==fr);labels=sorted(set(groups[mask]));folds=[(mask&(groups!=g),mask&(groups==g)) for g in labels]
            base={'mean':np.empty((len(rs),0)),'length':lens}
            if target=='effect':base.update(native_margin=ms[:,None],budget=budget[:,None],margin_and_budget=np.c_[ms,budget])
            all_metrics={}
            def score(method,x):
                pred=np.full(len(rs),np.nan)
                for tr,te in folds:pred[te]=ridge(np.asarray(x,dtype=float),y,tr,te)
                err=np.abs(pred-y);m=float(np.mean([err[te].mean() for _,te in folds]));all_metrics[method]=m
                if method.startswith('random:'):npreds[int(target=='effect'),int(method.split(':')[1]),mask]=pred[mask]
                else:
                    for j in np.where(mask)[0]:rs[j]['target_forecasts'].setdefault(target,{})[method]=float(pred[j])
                return m
            candidate=score('B39',all_a[:,units])
            for key,x in base.items():score(key,x)
            rand=[score('random:'+str(i),all_a[:,j]) for i,j in enumerate(draws)]
            wins=sum(candidate<m for m in rand);baselines={k:all_metrics[k] for k in base}
            stats[target][fr]=dict(n=int(mask.sum()),categories=len(folds),candidate=candidate,baselines=baselines,random_quantiles=np.quantile(rand,[.05,.5,.95]).tolist(),wins=wins,passed=wins>=122 and candidate<min(baselines.values()))
            metrics[f'{target}/{fr}']=all_metrics
    for i,r in enumerate(rs):
        if eligible[i]:
            for j,t in enumerate(('margin','effect')):r['target_forecasts'][t]['random_median']=float(np.median(npreds[j,:,i]))
        else:r['missing_forecast']='Did not meet original common-dose matching in all arms'
    save(D/'draw-metrics.json',metrics);write_lines(D/'case_results.jsonl',rs);shutil.copyfile(dose/'questions.jsonl',D/'questions.jsonl')
    np.savez_compressed(D/'random-forecasts.npz',ids=[r['case_id'] for r in rs],units=units,random_units=draws,predictions=npreds,eligible=eligible)
    save(D/'conclusion.json',dict(run=read(D/'registration.json')['id'],parent=pc['run'],dose=old_id,table=stats,accepted=int(eligible.sum()),missing=int((~eligible).sum()),families=sorted(set(groups))))
    print(json.dumps(stats,ensure_ascii=False),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='register':register(sys.argv[2])
    else:analyse()
