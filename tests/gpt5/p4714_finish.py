"""Verify local artifacts and index raw data. Never register a center run."""
from p4714_score import *
from p4714_disjoint import L
import json
def finish():
    check_write(R,1<<28);z={}
    for base in [R,L]:
        old.verify(base/'seal.json')
        z[base.name]={}
        per=NT*(48 if base==R else 8)
        with (base/'case_results.jsonl').open('r',encoding='utf8')as fp:
            for tag in MODELS:
                f=base/tag[0]
                for pool in ['done','forecast']:
                    for file,h in read(f/(pool+'.json')).items():assert sha(f/file)==h
                assert read(f/'plan.json')['seal']==sha(base/'seal.json')
                runs=(f/'progress.log').read_text('utf8').splitlines()
                for k in ['summary','receiver','audit','direction','detail','robust']:
                    assert (base/(tag+'_'+k+'.json')).exists()
                a=read(base/(tag+'_audit.json'))
                assert len(a['checks'])==(58 if base==R else 57) and max(a['runtime'].values())<.005
                c=read(base/(tag+'_summary.json'));b=c['behavior'];p=c['predict'];u=c['causal']
                d=read(base/(tag+'_detail.json'));w=read(base/(tag+'_receiver.json'))
                tok=read(base/(tag+'_robust.json'))
                y=dict(np.load(f/'test.npz'));v=dict(np.load(f/'control.npz'));count=0
                doc=read(base/(tag+'.json'))
                for i in range(per):
                    row=json.loads(next(fp))
                    assert row['model']==tag and row['ids']==doc[row['source']][row['sourceRow']]['ids']
                    if row['interventionRow'] is not None:
                        assert np.array_equal(row['scores'],y['000'][count])
                        count+=1
                    assert np.array_equal(row['nameScores'],v['name'][i])
                assert count==NT*8
                if base==L:assert tok['frequencies'][0]==48 and len(tok['componentSizes'])==48
                z[base.name][tag]=dict(snapshot=doc['model'],begin=runs[0],end=runs[-1],numericalChecks=len(a['checks']),
                    eligible=b['pairs'],semanticPass=b['test']['passed'],nameHits=[b['test'][r]['nameHits']for r in ['same','other']],
                    colorWinners=d['winner']['000'],colorSwitches=d['naturalChanged'],causalR=u['replay'],rescue=u['all'],
                    sharedRescuePass=u['rescued'],forecastPass=p['passBoth'],h14={k:p[k]['h14']for k in ('full','onTop','peer')},
                    exploratoryReceiver=w)
            assert not fp.read()
    write(R/'conclusion.json',dict(phase=4714,modelOrder=list(MODELS),seed=4714,status='local CUDA and numerical checks only',
        center=False,independentReplication=False,scope='English two-label forced object first-token choices and 11-color candidate preferences. Not free generation or knowledge editing.',
        files='For each panel: model JSON with input IDs, case_results.jsonl with group and row indices, q/g/l dirs with train, control, forecast and test NPZ. test.npz and train.npz arms ordered as in p4714_predict. Each forecast was committed before its held-out B14. Disjoint is an added check using the original training data.',
        report='README.md',protocol='protocol.md',colorOrder=colors,armOrder=arms,results=z))
    files=[f for f in R.rglob('*')if f.is_file()and f!=R/'final.json']+list((ROOT/'tests/gpt5').glob('p4714_*.py'))
    assert all((R/(name+'.png')).exists()for name in ('rescue','prediction','behavior','replay','receiver'))
    assert (R/'README.md').exists()
    write(R/'final.json',{str(f.relative_to(ROOT)):sha(f)for f in sorted(files)})
    old.verify(R/'final.json')
    print('verified',len(files),sum(f.stat().st_size for f in files),'bytes')
if __name__=='__main__':finish()
