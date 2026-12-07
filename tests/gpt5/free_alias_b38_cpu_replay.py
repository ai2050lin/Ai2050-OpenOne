"""Register and verify the completed CPU calculation under the original frozen scoring rules."""
import importlib.util
import json
from pathlib import Path
import shutil
import numpy as np
from threadpoolctl import threadpool_limits
import free_alias_b38_split as original
from green_source_shape_technical import (CENTER,TOKEN_FILE,Center,Client,assert_closed,checked_dir,digest,file_sha,read,readback,save,validate_plan,write_questions)


OUT=original.OUT.parent/'free_alias_b38_cpu_replay_v1'
METHOD='free-alias-b38-cpu-replay.v1'
RUN='free-alias-b38-cpu-replay-v1'


def main():
    checked_dir(OUT,96*2**20,operation='B38原场的冻结CPU复算')
    client=Client(CENTER,token_file=TOKEN_FILE);center=Center(CENTER,TOKEN_FILE);assert_closed(center)
    loc=read(original.OUT/'run-location.json');src=Path(read(Path(loc['record'])/'review.json')['scratch'])
    rec=client.request('/runs/'+loc['run_id']+'/receipt?verify=true')
    assert rec['readback_verified'] and rec['receipt_sha256']==read(original.OUT/'readback.json')['receipt_sha256']
    remote={a['name']:a['sha256'] for a in rec['artifacts']}
    names=['pilot-native.npz','cohort-native.npz','questions.jsonl','protocol.json','case_results.jsonl','technical.json',
           'test.py','browser-check.json','conclusion.json','replay-3d.html','b38-native-3d.html']
    hashes={n:file_sha(src/n) for n in names}
    assert all(hashes[n]==remote[n] for n in names)
    plan=read(src/'protocol.json')
    verify=dict(parent=loc['run_id'],receipt=rec['receipt_sha256'],objects=hashes,checks='Every stored pair and score must equal the original frozen program on the native field shards. Independently verify all four hs32 sign counts, majority baselines, absolute errors, gain of adding each term, behavior counts and sign-change landmark. No new hypothesis, family, ranking, node or GPU.')
    plan.update(title='B38红白写入原场在CPU上的逐题复算与评分复核',objective=verify['checks'],
                criteria=verify['checks'],analysis=dict(method_version=METHOD,selection=verify,code_sha256=file_sha(Path(__file__)),
                scoring_sha256=digest(verify),required_artifact_roles=['protocol','questions','case_results','results','log','script','reproducibility']))
    if not (OUT/'registration.json').exists():
        assert read(OUT/'centre-search.json')[METHOD]['total']==0 and not client.request('/runs?method='+METHOD+'&limit=1')['total']
        validate_plan(plan);pf=client.preflight(plan)
        assert any(r['run_id']==loc['run_id'] and 'same_acquisition_key' in r['reasons'] for r in pf['matches'])
        save(OUT/'protocol.json',plan);save(OUT/'preflight.json',pf)
        save(OUT/'registration.json',client.start(pf,RUN,'analysis_only','复核同一原场、原冻结规则、成功CPU评分及两个3D回放，原执行保留终态。',loc['run_id']))
    assert digest(read(OUT/'protocol.json'))==digest(plan)
    spec=importlib.util.spec_from_file_location('source_b38_cpu_locked',src/'test.py')
    frozen=importlib.util.module_from_spec(spec);spec.loader.exec_module(frozen)
    qs=original.lines(src/'questions.jsonl')
    with threadpool_limits(limits=4):
        rows=frozen.pair_results(src,qs);panels=frozen.score(rows)
    assert rows==original.lines(src/'case_results.jsonl')
    as_native=json.loads(json.dumps(panels,default=lambda v:v.item(),allow_nan=False))
    assert as_native==read(src/'conclusion.json')['panels']
    for key,rpt in as_native.items():
        p,k=key.split('/');by=lambda s:[r for r in rows if (r['split'],r['shift'],r['frame'],r['part'])==(s,0,int(k),p)]
        fit,held=by('discovery'),by('new')
        def values(rs):
            return np.array([np.subtract(r['values'][1],r['values'][0]) for r in rs])
        f,h=values(fit),values(held)
        def forecast(v):return np.stack([v[:,3],v[:,2],v[:,1]+v[:,3]-v[:,2]],axis=1)
        pred=forecast(h)+np.median(f[:,4,None]-forecast(f),axis=0)
        mae=abs(pred-h[:,4,None]).mean(axis=0)
        for j,t in [(1,'mlp'),(2,'attention')]:
            scores=rpt['increments'][t];np.testing.assert_allclose([scores['mae_full'],scores['mae_without'],scores['gain']],
                    [mae[0],mae[j],1-mae[0]/mae[j]],rtol=1e-12)
        eh=h[abs(h[:,4])>=.5];ef=f[abs(f[:,4])>=.5];y=np.sign(eh[:,4]);base=np.sign(np.sign(ef[:,4]).sum())
        assert np.all(eh[:,0]!=0) and base!=0
        acc=np.mean(np.sign(eh[:,0])==y);prior=np.mean(base==y)
        np.testing.assert_allclose([acc,prior,acc-prior],[rpt['direction'][t] for t in ('accuracy','baseline','gain')])
        assert sum(sorted(r['measured_first'])==[1151,5782] for r in held)==rpt['redwhite_swaps']
    for r in rows:
        d=np.array(r['values'])
        sep=((d[1]>=.25)&(d[0]<=-.25)).astype(int)-((d[0]>=.25)&(d[1]<=-.25)).astype(int)
        assert r['sep']==sep.tolist()
    write_questions(OUT/'case_results.jsonl',rows);shutil.copyfile(src/'questions.jsonl',OUT/'questions.jsonl')
    assert file_sha(OUT/'case_results.jsonl')==hashes['case_results.jsonl']
    save(OUT/'conclusion.json',dict(panels=as_native,rows=len(rows),independent_arithmetic_checks='four panels and every separation sign',gpu_seconds=0,
                                    source=verify,original_execution='failed at JSON serialization after native capture and scoring'))
    (OUT/'runtime.log').write_text('Same-machine CPU reconstruction passed. No additional model forward or independent node replication.\n',encoding='utf8')
    roles={'protocol.json':'protocol','questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results','runtime.log':'log',
           'centre-search.json':'reproducibility','preflight.json':'reproducibility','registration.json':'reproducibility'}
    script=Path(__file__);shutil.copyfile(script,OUT/script.name);roles[script.name]='script'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='core') for n,v in roles.items()]))
    receipt=client.submit(RUN,OUT/'archive-files.json','completed','两阶段实测原场的264个视图、四格冻结结果及独立算术核对通过。')
    readback(center,OUT,RUN,receipt);print('Verified',len(receipt['artifacts']))


if __name__=='__main__':main()
