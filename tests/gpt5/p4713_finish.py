from p4713_score import *
def finish():
    check_write(R,1<<30);old.verify(R/'seal.json')
    summary={};cases=0
    with (R/'case_results.jsonl').open('w',encoding='utf8')as fp:
        for tag in MODELS:
            f=R/tag[0];sam=read(R/f'{tag}.json')
            log=(f/'progress.log').read_text('utf8').splitlines()
            checks=read(R/f'{tag}_audit.json')
            assert len(checks['checks'])==35 and max(checks['runtime'].values())<.005
            for f0 in ['done','forecast']:
                for k,h in read(f/(f0+'.json')).items():assert sha(f/k)==h
            z=read(R/f'{tag}_summary.json');diag=read(R/f'{tag}_diagnostic.json')
            within=read(R/f'{tag}_specific.json')['secant14']['within']
            fcase=R/f'{tag}_cases.jsonl'
            rr=fcase.read_text('utf8').splitlines()
            assert len(rr)==M
            y=np.load(f/'results.npz')
            for i,r in enumerate(rr):
                j=json.loads(r)
                assert np.array_equal(j['scores'],y['native'][i]) and sam['rows'][i]['ids']==j['ids']
                assert j['arm']==(i//4 if i%4==0 else None)
                fp.write(json.dumps(dict(model=tag,cases=fcase.name,line=i+1,row=i,first=j['first'],arm=j['arm'],data=f'{tag[0]}/results.npz'))+'\n')
                cases+=1
            summary[tag]=dict(snapshot=sam['model'],start=log[0],end=log[-1],checks=len(checks['checks']),
                qualification=z['behavior']['pass'],forecast=z['metricPass'],effects=z['gains'],name=[z['behavior'][k]['nameCounts']for k in ('in','out')],
                joint=z['rescue']['joint']['R'],blind=z['rescue']['blind']['R'],exploratoryWithin=within,
                groupCalibration='matched donor block, 16 blocks',sourceReadout={k:z['source'][k]['A']['R']for k in pieces})
    write(R/'conclusion.json',dict(phase=4713,modelOrder=list(MODELS),seed=4713,heldoutRows=cases,
      status='local CUDA, numerical replay of metrics only',center=False,production=False,independentReplication=False,
      scope='synthetic English color preference. Two-group membership, single-token candidates. No fact editing.',
      data='per model: names, single, dist, rows and extra in model JSON; name, single, dist, native and interventions in results.npz; extra and rows contribute D. forecast.npz holds early output, fit operator, kernels.',
      extra='secondary.md defined before first forecast. *_specific.json is post-hoc after Qwen.',
      report='README.md',protocol='protocol.md',result=summary))
    files=[p for p in R.rglob('*')if p.is_file()and p!=R/'final.json']+list((ROOT/'tests/gpt5').glob('p4713_*.py'))
    write(R/'final.json',{str(p.relative_to(ROOT)):sha(p)for p in sorted(files)})
    old.verify(R/'final.json')
    print(len(files),sum(p.stat().st_size for p in files),'bytes',cases,'rows')
if __name__=='__main__':finish()
