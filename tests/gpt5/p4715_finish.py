from p4715_score import *
import json
def finish():
    check_write(R,1<<28)
    groups=read(R/'groups.json')
    out={}
    for tag in MODELS:
        def load(k):return read(R/f'{tag}_{k}.json')
        cal=verify15('cal',tag);cross=verify15('cross',tag)
        snapshot=read(R/f'{tag}.json')
        d=dict(np.load(cal/'natural.npz'))
        a=load('audit');q=load('score');b=load('behavior')['test'];loc=load('local')
        assert len(a['checks'])==55 and max(a['run'].values())<.005
        with (R/f'{tag}_cases.jsonl').open('r',encoding='utf8')as fp:
            for i in range(16*N):
                r=json.loads(next(fp))
                assert r['ids']==snapshot['main'][i]['ids'] and r['pair']==i//8
                assert np.array_equal(r['label'],d['label'][i//8,i%8])
                assert r['strict']==bool(i//8-N in b['masks']['qualified'])
            assert not fp.read()
        def bounds(f):
            log=(f/'progress.log').read_text('utf8').splitlines()
            return [log[0],log[-1]]
        out[tag]=dict(snapshot=snapshot['model'],numericalChecks=len(a['checks']),calibration=bounds(cal),crossing=bounds(cross),
            qualification=load('funnel')['funnel'],behaviorPass=b['passed'],rescuePass=q['rescue']['passed'],
            semanticsPass=q['semantic'],predictPass=q['prediction']['joint'],endpoint={k:q['prediction'][k]['passed']for k in tasks},
            active=q['rescue']['donor']['raw'],wrong=q['rescue']['wrong']['raw'],random=q['rescue']['noise']['raw'],
            heldout_h14={k:q['prediction'][k]['h14']['R']for k in tasks},variance=q['structure']['slope'],otherDonors=loc['otherDonorsWithin'])
    assert all((R/(k+'.png')).is_file() for k in ['banana','forecast','calibration','rescue','components'])
    assert all((R/(k+'.md')).is_file() for k in ['README','appendix','protocol','design'])
    write(R/'conclusion.json',dict(phase=4715,modelOrder=list(MODELS),center=False,client=False,independentReplication=False,
        status='local CUDA and numerical review only',colors=colors,seed=4715,trainPairs=80,testPairs=80,donors=groups[160:],
        coordinates='Per model: cal/tagInitial/natural.npz uses main group then rev,swap,q, with label, controls [direct,ordinal], name [letter,ordinal]. cross/tagInitial/test.npz grid axes = heldout pair, order, donor, dose, color. 2-dose arrays ordered negative then positive. forecast.npz axes = method,pair,order,donor,value.',
        results=out))
    files=[f for f in R.rglob('*') if f.is_file()and f!=R/'final.json']+list((ROOT/'tests/gpt5').glob('p4715_*.py'))
    write(R/'final.json',{str(f.relative_to(ROOT)):sha(f)for f in sorted(files)})
    old.verify(R/'final.json')
    print('verified',len(files),sum(f.stat().st_size for f in files))
if __name__=='__main__':finish()
