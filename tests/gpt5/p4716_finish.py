from p4716_score import *
import json
def finish():
    check_write(R,1<<28)
    out={}
    with (R/'case_results.jsonl').open('w',encoding='utf8') as sink:
        for tag in MODELS:
            def load(k):return read(R/f'{tag}_{k}.json')
            cal=verify16('cal',tag);cross=verify16('cross',tag)
            doc=read(R/f'{tag}.json')
            d=dict(np.load(cal/'natural.npz'))
            a=load('audit');q=load('score');b=load('behavior');loc=load('profile')
            assert len(a['checks'])>=115 and max(a['run'].values())<.005
            for i,r in enumerate(doc['rows']):
                field='name' if r['mode']in ('ordinal','name')else 'color'
                z=d[field][i]
                choices=readgroups[r['g']]if field=='name' else colors
                assert len(z)==len(choices)
                ix=r['g']-80
                sink.write(json.dumps(dict(model=tag,row=i,**r,candidates=choices,scores=z.tolist(),winner=choices[int(z.argmax())],
                    strict=ix in b['XY']['masks']['qualified'],stableDifferent=ix in b['XY']['masks']['different'],
                    inputOrder=readgroups[r['g']],singlePreference=b['XY']['pref'][ix]),ensure_ascii=False)+'\n')
            def bounds(f):
                log=(f/'progress.log').read_text('utf8').splitlines()
                return [log[0],log[-1]]
            main={k:q['forecast'][k][1]for k in tasks}
            out[tag]=dict(snapshot=doc['model'],numericalChecks=len(a['checks']),calibration=bounds(cal),crossing=bounds(cross),
                qualification=b['XY']['strict'],behaviorPass=b['XY']['passed'],orderPass=b['orderPass'],rescuePass=q['rescue']['passed'],
                predictPass=q['joint'],main=main,stability=q['stability'],matched=q['rescue']['match'],noise=q['rescue']['noise'],sample=q['sample'])
    with (R/'case_results.jsonl').open(encoding='utf8')as src:
        for j,l in enumerate(src):
            x=json.loads(l)
            assert x['row']==j%6720 and x['winner']==x['candidates'][np.argmax(x['scores'])]
        assert j+1==20160
    assert all((R/(k+'.png')).is_file() for k in ['order','forecast','rescue','depth','flour'])
    assert all((R/(k+'.md')).is_file() for k in ['README','appendix','protocol','design'])
    write(R/'conclusion.json',dict(phase=4716,modelOrder=list(MODELS),center=False,client=False,independentReplication=False,
        status='local CUDA and numerical review only',colors=colors,seed=4716,trainPairs=80,testPairs=80,donors=readgroups[164:],
        coordinates='case_results.jsonl carries all 6720 natural rows per model. Each tag atlas.npz is [heldout pair, object order, XY then YX, donor, h, output]. depth.npz adds sign and block B14+ instead of output. cross/tagInitial/test{0,1}.npz use one statement label order per file. grid adds sign before output. See arms.json for order. Token ids and exact prompts in model json. h=.125,.25,.5.',
        results=out))
    files=[f for f in R.rglob('*')if f.is_file()and f!=R/'final.json']+list((ROOT/'tests/gpt5').glob('p4716_*.py'))
    write(R/'final.json',{str(f.relative_to(ROOT)):sha(f)for f in sorted(files)})
    old.verify(R/'final.json')
    print('verified',len(files),sum(f.stat().st_size for f in files))
if __name__=='__main__':
    readgroups=read(R/'groups.json')
    finish()
