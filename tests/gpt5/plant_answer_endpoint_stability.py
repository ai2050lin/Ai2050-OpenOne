"""Separate final-answer changes from transfer errors when plants are renamed or rephrased."""
from collections import defaultdict
import json
from pathlib import Path
import shutil
from urllib.parse import urlencode

import numpy as np
from scipy.stats import binomtest
import plant_answer_alias_transfer as parent
from green_source_shape_technical import (CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,
                                         file_sha,read,readback,save,validate_plan,write_questions)
from white_source_shape_field_preflight import lines

OUT=parent.OUT.parent/'plant_answer_endpoint_stability_v1'
RUN='plant-answer-endpoint-stability-v1'
METHOD='plant-answer-endpoint-stability.v1'
RULE=dict(
    scope='Retrospective on 48 open genera from the crossed flower/fruit prompts. Only native first-step logits and complete archived greedy answers. No training, layer choice, GPU, lockbox or causal claim.',
    native='Each genus contributes two distinct unordered edges to each factor: rename common/Latin holding frame, or change frame holding name. Average the two edges per genus. Primary endpoints: (1) fraction of edges on which at least one fully generated organ answer differs (grey equals gray; other strings compared literally), (2) mean absolute distance of the 11-colour final fruit-minus-flower vectors. Claim greater sensitivity to name only if all 48 genera have 4 complete EOS panels, the disagreement increase is >=0.15 and target-vector MAE ratio >=1.25, with both one-sided paired genus sign tests p*2<=.05. Report separate flower/fruit distances and answers, censored or invalid output separately.',
    donors='Use previously frozen name-only forecasts without refitting: for each target and opposite-name donor panel, keep genera with two valid answers that agree organ-by-organ across the two names. Use other stable genera for symmetrical permutation. Compare correct identity against all other eligible donors within (A) family, (B) family and the two actual output colours, (C) family, both colours, and actual donor name token count. All panels and failures stored. This conditions on outputs and evaluates association only, not a deployable predictor.',
    gate='Per condition require all four panels >=12 eligible genera from >=6 families, >=10% reduction in family-balanced MAE (first average over other donors, then genus, then families equally), 9999 fixed-seed stratum permutations with one-sided p*12<=.05. Exact ties count against positive sign claims and are dropped in genus sign tests. Empty cells explicitly missing. Four panels are repeated observations on the same plants.')


def sign_test(differences):
    arr=np.array(differences);nz=np.abs(arr)>1e-12
    wins=int(np.sum(arr>1e-12));n=int(nz.sum())
    p=binomtest(wins,n,.5,alternative='greater').pvalue if n else 1.
    return dict(wins=wins,non_ties=n,ties=len(arr)-n,adjusted_p=float(min(1.,2*p)))


def canonical(text):
    return 'gray' if text=='grey' else text


def compute(work):
    src=lines(parent.OUT/'case_results.jsonl')
    qs={r['case_id']:r for r in lines(parent.OUT/'questions.jsonl')}
    res={r['case_id']:r for r in lines(work/'case_results.jsonl')}
    cases={}
    for r in src:
        ids=r['ids'];arms=[res[i] for i in ids]
        assert [a['part'] for a in arms]==['flower','fruit'] and [a['output'] for a in arms]==r['output']
        assert all(qs[j]['gbif']==qs[ids[0]]['gbif'] for j in ids)
        scores=np.array([a['scores'] for a in arms])
        scores-=scores.mean(-1,keepdims=True)
        delta=scores[1]-scores[0]
        np.testing.assert_allclose(delta,r['native'],atol=1e-9,rtol=0)
        cases[r['genus'],r['mode'],r['frame']]=dict(row=r,raw=r['output'],words=[canonical(t) for t in r['output']],
            valid=all(a['valid'] for a in arms),ended=all(a['eos'] for a in arms),scores=scores,delta=delta,gbif=qs[ids[0]]['gbif'])
    genera=sorted({k[0] for k in cases})
    assert len(genera)==48 and len(cases)==192
    entries=[];genus_stats=[]
    for g in genera:
        assert len({c['gbif'] for k,c in cases.items() if k[0]==g})==1
        stats={}
        for typ in ('name','frame'):
            arms=[(cases[g,'common',f],cases[g,'latin',f]) for f in (0,1)] if typ=='name' else [
                (cases[g,m,0],cases[g,m,1]) for m in ('common','latin')]
            edge_stats=[]
            for a,b in arms:
                x,y=a['row'],b['row'];complete=a['ended'] and b['ended']
                same=[s==t for s,t in zip(a['words'],b['words'])]
                distance=float(abs(a['delta']-b['delta']).mean())
                organ_dist=abs(a['scores']-b['scores']).mean(-1).tolist()
                z=dict(genus=g,axis=typ,ids=[x['ids'],y['ids']],outputs=[a['raw'],b['raw']],refs=x['references'],
                       valid=a['valid'] and b['valid'],complete=complete,same=same,unchanged=all(same),
                       delta_mae=distance,organ_mae=organ_dist,native=[x['native'],y['native']],
                       centre_scores=[a['scores'].tolist(),b['scores'].tolist()])
                entries.append(z);edge_stats.append(z)
            stats[typ]=dict(disagreement=np.mean([not e['unchanged'] for e in edge_stats]),mae=np.mean([e['delta_mae'] for e in edge_stats]))
        genus_stats.append(stats)
    summary={}
    for axis in ('name','frame'):
        group=[e for e in entries if e['axis']==axis]
        summary[axis]=dict(n=len(group),complete=sum(e['complete'] for e in group),valid=sum(e['valid'] for e in group),
                           same_both=sum(e['unchanged'] for e in group),same_flower=sum(e['same'][0] for e in group),same_fruit=sum(e['same'][1] for e in group),
                           delta_mae=float(np.mean([e['delta_mae'] for e in group])),
                           organ_mae=np.mean([e['organ_mae'] for e in group],axis=0).tolist())
    shift=float(np.mean([g['name']['disagreement']-g['frame']['disagreement'] for g in genus_stats]))
    ratio=summary['name']['delta_mae']/summary['frame']['delta_mae'] if summary['frame']['delta_mae']>0 else None
    tests={k:sign_test([g['name'][k]-g['frame'][k] for g in genus_stats]) for k in ('disagreement','mae')}
    behavior=dict(groups=summary,disagreement_increase=shift,mae_ratio=ratio,sign_tests=tests,
                  passed=bool(all(v['complete']==96 for v in summary.values()) and shift>=.15 and ratio is not None and ratio>=1.25
                              and all(t['adjusted_p']<=.05 for t in tests.values())))
    results={};details=[]
    conditions=('family','family_words','family_words_length')
    rng=np.random.default_rng(372301)
    for mode in ('common','latin'):
        other='latin' if mode=='common' else 'common'
        for frame in (0,1):
            panel=f'{mode}-{frame}';results[panel]={}
            eligible={}
            for g in genera:
                a,b=cases[g,mode,frame],cases[g,other,frame]
                tr=a['row']['transfers']['name']['family']
                assert tr['right_ids']==b['row']['ids']
                status=('unfinished' if not(a['ended'] and b['ended']) else 'invalid' if not(a['valid'] and b['valid'])
                        else 'changed' if a['words']!=b['words'] else 'stable')
                r=dict(genus=g,panel=panel,family=a['row']['family'],donor_length=b['row']['length'],ids=a['row']['ids'],
                       source_ids=b['row']['ids'],output=a['raw'],source_output=b['raw'],status=status,groups={})
                details.append(r)
                if status=='stable':eligible[g]=(r,a,tr)
            for cond in conditions:
                strata=defaultdict(list)
                for g,(r,a,_) in eligible.items():
                    key=(r['family'],tuple(a['words']) if cond!='family' else (),r['donor_length'] if cond=='family_words_length' else None)
                    strata[key].append(g)
                stats=defaultdict(list);sim=defaultdict(list)
                for (family,_,_),group in strata.items():
                    n=len(group)
                    if n<2:
                        eligible[group[0]][0]['groups'][cond]=dict(status='no_matching_donor');continue
                    costs=np.empty((n,n))
                    for i,g in enumerate(group):
                        rec,a,tr=eligible[g]
                        peers={t['genus']:t for t in tr['donors']}
                        for j,h in enumerate(group):
                            pred=tr['right'] if i==j else peers[h]['forecast']
                            cost=float(abs(np.asarray(pred)-a['delta']).mean())
                            archived=tr['right_mae'] if i==j else peers[h]['mae']
                            if abs(cost-archived)>1e-9:raise ValueError('Donor loss differs from source')
                            costs[i,j]=cost
                        other_loss=float(np.delete(costs[i],i).mean())
                        stats[family].append((costs[i,i],other_loss))
                        rec['groups'][cond]=dict(status='matched',donors=[h for h in group if h!=g],right_mae=float(costs[i,i]),other_mae=other_loss)
                    permutations=rng.random((9999,n)).argsort(axis=1)
                    sim[family].append(costs[np.arange(n)[None,:],permutations])
                nf=len(stats);ng=sum(len(vals) for vals in stats.values())
                record=dict(stable=len(eligible),matched_genera=ng,matched_families=nf,singletons=len(eligible)-ng,passed=False,gain=None,corrected_p=None)
                if nf:
                    right,wrong=np.mean([np.mean(v,axis=0) for v in stats.values()],axis=0)
                    null=np.mean([np.concatenate(v,1).mean(1) for v in sim.values()],axis=0)
                    adj=min(1.,12*(1+int((null<=right+1e-12).sum()))/10000)
                    gain=float(1-right/wrong) if wrong>0 else None
                    record.update(right_mae=float(right),other_mae=float(wrong),gain=gain,corrected_p=adj,
                                  passed=bool(nf>=6 and ng>=12 and gain is not None and gain>=.1 and adj<=.05))
                results[panel][cond]=record
    write_questions(OUT/'case_results.jsonl',entries)
    write_questions(OUT/'stable-donors.jsonl',details)
    save(OUT/'conclusion.json',dict(native=behavior,stable_output=results,
        donor_gates={c:all(p[c]['passed'] for p in results.values()) for c in conditions},new_gpu_seconds=0))
    lib=parent.swap.previous.HERE.parents[1]/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    page=(parent.swap.previous.HERE/'plant_endpoint_replay.html').read_text(encoding='utf8').replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',(lib.parent.parent/'LICENSE').read_text(encoding='utf8'))
    (OUT/'native-3d.html').write_text(page.replace('__DATA__',json.dumps(dict(edges=entries,colors=parent.swap.previous.parent.layers.COLORS,
        limit=max(abs(v) for e in entries for vs in e['native']+sum(e['centre_scores'],[]) for v in vs))).replace('</','<\\/')),encoding='utf8')


def main():
    checked_dir(OUT,64*2**20,operation='花果换名真实回答与同答供体分析')
    cli,center=Client(CENTER,token_file=TOKEN_FILE),Center(CENTER,TOKEN_FILE);assert_closed(center)
    h=parent.swap.check(cli,parent.OUT,parent.RUN,['questions.jsonl','case_results.jsonl','protocol.json'])
    path,origin=parent.swap.previous.source(cli,parent.swap.previous.parent.OUT,('case_results.jsonl','protocol.json'))
    scripts=[Path(__file__),parent.swap.previous.HERE/'plant_endpoint_replay.html']
    rules=dict(rules=RULE,parents=[h,origin],code={p.name:file_sha(p) for p in scripts})
    if not (OUT/'registration.json').exists():
        hist={}
        for k,v in [('method',METHOD),('q','同株'),('q','同答'),('q','花果')]:
            r=cli.request('/runs?'+urlencode({k:v,'limit':100}));hist[v]=dict(total=r['total'],ids=[t['id'] for t in r['items']])
        if hist[METHOD]['total']:raise ValueError('Existing registration')
        save(OUT/'centre-search.json',hist)
        plan=read(parent.OUT/'protocol.json')
        plan.update(title='换名与改问法的真实选色变化及同答供体检验',objective=RULE['native'],principle=RULE['donors'],
                    criteria=RULE['gate'],hypothesis='Renaming changes native endpoint and natural answers more than rephrasing; identity transfer may still distinguish stable cases.',
                    alternatives='Lexical priors, invalid or truncated answers, collinear word length and small stable-donor strata.',
                    analysis=dict(method_version=METHOD,selection=rules,code_sha256=digest(rules['code']),scoring_sha256=digest(rules),required_artifact_roles=['questions','case_results','protocol','results','script','log','reproducibility']))
        validate_plan(plan);check=cli.preflight(plan)
        if not any(m['run_id']==parent.RUN and 'same_acquisition_key' in m['reasons'] for m in check['matches']):raise ValueError('Missing parent')
        save(OUT/'protocol.json',plan);save(OUT/'preflight.json',check)
        save(OUT/'registration.json',cli.start(check,RUN,'analysis_only','区分模型终点变化与同答条件下的换名预测，登记完整样本和供体缺口。',parent.RUN))
    if read(OUT/'protocol.json')['analysis']['selection']!=rules:raise ValueError('Frozen plan changed')
    shutil.copyfile(parent.OUT/'questions.jsonl',OUT/'questions.jsonl');compute(path)
    (OUT/'runtime.log').write_text('Read native logits and all natural answers; scored distinct edges and stable-output donor strata.\n',encoding='utf8')
    files={'protocol.json':'protocol','preflight.json':'reproducibility','centre-search.json':'reproducibility','registration.json':'reproducibility',
           'questions.jsonl':'questions','case_results.jsonl':'case_results','stable-donors.jsonl':'derived','native-3d.html':'derived','conclusion.json':'results','runtime.log':'log'}
    for p in scripts:shutil.copyfile(p,OUT/p.name);files[p.name]='script' if p.suffix=='.py' else 'reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='core') for n,v in files.items()]))
    rec=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else cli.submit(RUN,OUT/'archive-files.json','completed','原模型自然终点、同答样本和全部供体缺口。')
    readback(center,OUT,RUN,rec);print('Verified',rec['receipt_sha256'],flush=True)


if __name__=='__main__':main()
