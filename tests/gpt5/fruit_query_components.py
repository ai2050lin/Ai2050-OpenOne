"""Freeze, reproduce and test equal-dose query-source decompositions on new seed observations."""
from collections import defaultdict
from functools import partial
from pathlib import Path
import os
import sys
import time
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from fruit_competition_protocol import OUT,OLD,ROOT,RULE,ENTRY,I,freeze,versions,read,rows,save,file_sha,digest,write_lines,checked_dir
import fruit_competition_ops as C
from real_object_color_material import COLORS

def summarize(values,func,valid=lambda r:True):
    families=defaultdict(list)
    for r in values:families[r['family'],r['trial']].append(r)
    selected=[(f,t,float(np.mean([func(r) for r in group]))) for (f,t),group in families.items() if len(group)==4 and all(valid(r) for r in group)]
    cis=[];rng=np.random.default_rng(314602)
    for idx in (0,1):
        clusters=defaultdict(list)
        for row in selected:clusters[row[idx]].append(row[2])
        if not clusters:cis.append(None);continue
        table=np.array([[sum(v),len(v)] for v in clusters.values()])
        sims=table[rng.integers(len(table),size=(16000,len(table)))].sum(1)
        cis.append(np.quantile(sims[:,0]/sims[:,1],[.005,.995]).tolist())
    return dict(eligible=len(selected),pairs=len(families),mean=float(np.mean([r[2] for r in selected])) if selected else None,pair_ci99=cis[0],trial_ci99=cis[1])

def passes(stat,threshold):
    return bool(stat['eligible']>=.8*stat['pairs'] and stat['mean'] is not None and stat['mean']>threshold and min(stat[k][0] for k in ('pair_ci99','trial_ci99'))>0)

def interaction(r):
    a=r['margins']
    return a['both']-a['own']-a['rival']+a['native']

def measure(edits,correction=None):
    results={}
    for f in range(2):
        frame=[r for r in edits if r['frame']==f]
        joint=np.abs([interaction(r) for r in frame])
        swap=np.abs([r['margins']['full']-r['margins']['native'] for r in frame])
        checks=all(r['equal'] and r['sum_error']<=.0001 and r['native_error']<=.02 for r in frame)
        dose=summarize(frame,lambda r:r['target'],lambda r:r['dose_ok'])
        contrasts={}
        def raw(r):return r['margins']['own']-r['margins']['rival']
        def corrected(r):
            a=r['margins']
            return (a['rot_rival']-a['same_rival'])-(a['rot_own']-a['same_own'])
        for key,fn in [('raw_own_minus_rival',raw),('same_rival_dominance',corrected),('same_own_minus_rival',lambda r:r['margins']['same_own']-r['margins']['same_rival']),('raw_delete_minus_swap',lambda r:r['margins']['delete']-r['margins']['full']),('same_delete_minus_swap',lambda r:r['margins']['same_delete']-r['margins']['same_full']),('interaction',interaction)]:
            contrasts[key]=summarize(frame,fn,(lambda r:r['dose_ok']) if key.startswith('same_') or key=='raw_own_minus_rival' else (lambda r:True))
        if correction and correction['enabled']:
            cs=correction['pooled_mean'];res=summarize(frame,lambda r:abs(interaction(r))-abs(interaction(r)-cs));res['passed']=passes(res,.25);contrasts['fixed_interaction_gain']=res
        flips=[r for r in frame if r['tops']['native']!=r['tops']['full']]
        margin_classes={}
        for key,group in [('flipped',flips),('high_margin_stable',[r for r in frame if r['margins']['native']>=5 and r not in flips])]:
            margin_classes[key]=dict(n=len(group),mean_start=float(np.mean([r['margins']['native'] for r in group])) if group else None)
        arm_means={}
        for key in C.ARMS:
            available=[r for r in frame if r['margins'][key] is not None]
            arm_means[key]=dict(n=len(available),drop=float(np.mean([r['margins']['native']-r['margins'][key] for r in available])) if available else None,
                flips=sum(r['tops']['native']!=r['tops'][key] for r in available),mean_kl=float(np.mean([r['kl'][key] for r in available])) if available else None)
        gate=bool(checks and dose['eligible']>=.8*dose['pairs'])
        results[str(f)]=dict(cases=len(frame),checks=checks,dose=dose,gate=gate,contrasts=contrasts,arms=arm_means,classes=margin_classes,flipped=[r['case_id'] for r in flips],
            interaction_median=float(np.median(joint)),swap_median=float(np.median(swap)),interaction_trigger=bool(np.median(joint)>.5 and np.median(joint)>.1*np.median(swap)),
            dominance=gate and passes(contrasts['raw_own_minus_rival'],1) and passes(contrasts['same_rival_dominance'],1))
    return results

def evaluate_b39(edits,qmap):
    panels={}
    for frame in range(2):
        group=[r for r in edits if r['frame']==frame];out={}
        for key in ('G','U','GU','bypass','remaining','all_mlp'):
            def margin(r,arm):
                q=qmap[r['case_id']];scores=r['B39']['arms'][arm]['scores']
                return scores[COLORS.index(q['own'])]-scores[COLORS.index(q['other'])]
            val=summarize(group,lambda r:margin(r,key)-r['margins']['full'])
            out[key]=dict(absolute=val)
            if key in ('GU','bypass','remaining'):
                def valid(r):
                    a=r['B39']['arms'];d=a[key]['dose'];v=a[key+'_rot']['dose']
                    return r['B39']['exact'] and min(d,v)>=.01 and .9<=v/d<=1.1
                diff=summarize(group,lambda r:margin(r,key)-margin(r,key+'_rot'),valid)
                out[key].update(matched=diff,passed=passes(diff,.10) and all(r['B39']['exact'] for r in group))
        panels[str(frame)]=out
    return panels

def collect():
    import torch
    from kv_bf_q14 import Engine
    from safetensors import safe_open
    from shared.dist_protocol.mechanism_trace import GpuLease
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);p=read(qp.parent/'protocol.json');s=p['analysis']['selection']
    assert versions()==s['versions'] and file_sha(qp)==p['dataset']['content_sha256'] and digest(p)==read(qp.parent/'preflight.json')['plan_sha256']
    assert all(file_sha(OUT/k)==v for k,v in s['files'].items()) and file_sha(ENTRY)==p['entrypoint_sha256']
    w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),4*2**30,operation='复算与独立种子选色因果检验');I.Q.P.checked_model_snapshot()
    qs=rows(qp);qmap={q['case_id']:q for q in qs};old=[q for q in qs if q['stage']!='seed'];new=[q for q in qs if q['stage']=='seed']
    parent={r['case_id']:r for r in rows(OLD/'case_results.jsonl')}
    records=[{k:v for k,v in parent[q['case_id']].items() if k!='intervention'}|dict(behavior_reuse=OLD.name) for q in old]
    arts={'sources.zip':'reproducibility'};report=dict(run=read(qp.parent/'review.json')['server_run_id'],state='running',rules=RULE)
    with ZipFile(w/'sources.zip','w',ZIP_DEFLATED) as z:
        for n in versions():z.write(ROOT/n,n)
        for n in s['files']:z.write(OUT/n,'material/'+n)
    def flush():
        write_lines(w/'case_results.jsonl',records);save(w/'conclusion.json',report)
        save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=role,retention='important') for n,role in arts.items()]))
    flush()
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode(),patch.object(I.Q.S,'BATCH',8):
        m=Engine()
        try:
            def paths(group,width,label):
                by={r['case_id']:r for r in records};out=[];files=[]
                for start in range(0,len(group),48):
                    result,name=C.capture(m,group[start:start+48],width,s,w,label+str(start//48));files.append(name)
                    for r in result:
                        native=by[r['case_id']]
                        r['equal'] &= native['first_token_id']==r['tops']['native'] and native['color_scores']==r['scores']['native']
                        if label=='old':
                            prev=parent[r['case_id']]['intervention']
                            r['equal'] &= all(prev['scores'][a]==r['scores'][b] and prev['tops'][a]==r['tops'][b] for a,b in [('query','full'),('source','delete')])
                        native['components']=r
                    out.extend(result);arts[name]='native_field';arts['B28-H21-WO.npy']='native_field';flush()
                return out,files
            diagnostics,_=paths(old,s['width_old'],'old')
            report['old']=measure(diagnostics);okay=all(v['checks'] for v in report['old'].values())
            correction=dict(enabled=all(v['interaction_trigger'] for v in report['old'].values()),pooled_mean=float(np.mean([interaction(r) for r in diagnostics])),old_cases=digest([r['case_id'] for r in diagnostics]),created=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
            save(w/'interaction-freeze.json',correction);arts['interaction-freeze.json']='reproducibility';report['correction']=correction|dict(sha=file_sha(w/'interaction-freeze.json'));flush()
            if okay:
                with patch.object(I.Q.S,'WIDTH',s['width_new']):
                    for start in range(0,len(new),144):
                        group=[q|dict(cohort='seed-'+str(start//144)) for q in new[start:start+144]]
                        native,answers,name=I.Q.S.strict_generate(m,group,s,w);del native
                        for q,r in zip(group,answers):
                            assert r['case_id']==q['case_id']
                            for key in ('id','stage','trial','arm','order','member','supplied','actual','own','other','crop_prior','first_row','last_row'):r[key]=q[key]
                        records.extend(answers);arts[name]='native_field';flush()
                report['behavior']=I.Q.gate([r for r in records if r['stage']=='seed']);flush()
                if report['behavior']['passed']:
                    fresh,files=paths([q for q in new if q['arm']=='linked'],s['width_new'],'seed')
                    report['fresh']=measure(fresh,correction);flush()
                    if all(v['gate'] for v in report['fresh'].values()):
                        for name in files:C.restore_b39(m,w,name,s,fresh,s['width_new']);flush()
                        report['B39']=evaluate_b39(fresh,qmap)
                    else:report['missing_B39']='Independent source reconstruction / achieved-dose eligibility failed.'
                else:report['missing_fresh']='Independent seed behavior did not pass both frozen wording gates.'
            else:report['missing_fresh']='Old source/head reconstruction or archived output identity did not pass.'
        finally:m.close()
    known={r['case_id'] for r in records}
    for q in qs:
        if q['case_id'] not in known:records.append(dict(case_id=q['case_id'],stage=q['stage'],missing=report['missing_fresh']))
    for r in records:
        if 'components' not in r:r['missing_components']=report.get('missing_fresh','Behavior-only control.')
    report.update(state='completed',cases=len(qs),measured=sum('output' in r for r in records));flush()

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='collect':collect()
