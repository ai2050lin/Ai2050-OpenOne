"""Validate both local runs and make a searchable index without copying raw arrays."""
from p4712_score_v2 import *
def finish():
    check_write(R,1<<30)
    for name in ['seal','repair']:old.verify(R/(name+'.json'))
    results={}
    with (R/'case_results.jsonl').open('w',encoding='utf8') as out:
        for tag in MODELS:
            f=R/tag[0];u=R/(tag[0]+'_cue')
            for path,seal in [(f,'seal'),(u,'repair')]:
                assert read(path/'plan.json')['seal']==sha(R/(seal+'.json'))
                for name,h in read(path/'done.json').items():assert sha(path/name)==h
                assert max(read(path/'audit.json').values())<.005
            doc=read(R/(tag+'.json'))
            audit=read(R/(tag+'_audit.json'))
            assert len(audit['checks'])==70
            x=read(R/(tag+'_causal.json'));p=read(R/(tag+'_predict.json'))
            s0=read(R/(tag+'_sources.json'));j=x['rescue']['joint']
            sel=np.load(u/'sources.npz')['sel']
            assert np.array_equal(sel,np.where((np.arange(N)&4)>0)[0])
            src=tag+'_cases.jsonl'
            cases=(R/src).read_text("utf8").splitlines()
            assert len(cases)==N
            win=[];hat=[]
            for i,line in enumerate(cases):
                r=json.loads(line);r0=doc['rows'][FIT+i]
                assert r['row']==i and r['text']==r0['text']
                if i&4:assert sel[r['armsRow']]==i
                else:assert r['armsRow'] is None
                win.append(int(np.argmax(r['native'])));hat.append(int(np.argmax(r['forecast'])))
                out.write(json.dumps(dict(model=tag,case_file=src,line=i+1,doc_index=FIT+i,
                      test_index=i,arm_and_source_index=r['armsRow'],group=r0['g'],first=colors[win[-1]],
                      forecast=colors[hat[-1]]))+'\n')
            truth=np.asarray(win).reshape(-1,2);h=np.asarray(hat).reshape(-1,2)
            change=truth[:,0]!=truth[:,1];pred=h[:,0]!=h[:,1]
            metrics=dict(actual=int(change.sum()),predicted=int(pred.sum()),both=int((change&pred).sum()),
                       both_endpoints=int((change&(truth==h).all(-1)).sum()))
            # Post-hoc: the normalized donor displacement and its recipient have equal norm.
            # Contrast geometrical reconstruction with the same intervention measured on A.
            trace=np.load(f/'arms.npz')['trace'].astype(float)
            assert np.allclose(trace[:,0,7,0],trace[:,0,7,1],atol=.005)
            assert trace[:,:,6,0].max()<.005
            matched={}
            for a,key in enumerate(['same','lex','frame','joint','noise']):
                donor,recip,xy=trace[:,:,a,:].transpose(2,0,1)
                assert donor.min()>0
                dot=xy*recip/donor
                matched[key]=ci(block(2*dot-recip**2),block(recip**2))
            results[tag]=dict(snapshot=doc['model'],replay=read(u/'audit.json'),behavior=x['gate'],
              exploratoryMatchedKeyR=matched,
              did=x['diff']['main'],net=x['net']['conflict'],transfer=bool(j['R'][1]>0 and j['overNoise'][1]>0),
              transferR=j['R'],forecast=p['passAll'],passedFields=[k for k,v in p.items()if isinstance(v,dict)and v.get('passAll')],
              projection={k:s0[k]['restMinusMark']for k in ('K','A')},exploratory_switch=metrics)
            print(tag,results[tag]['projection'],metrics,results[tag]['replay'])
    write(R/'conclusion.json',dict(phase=4712,status='local_cuda_rechecked',center=False,seed=4712,
          independentReplication=False,models=results,trainingGroups=TRAIN,holdoutGroups=TEST,perModel=N,
          old_mark_excluded=True,repair='repair.md',protocol='protocol.md',report='README.md',
          caution='Model preferences only. Winner and prediction joint gates failed. Donor doses use observed recipient half-length.'))
    files=[f for f in R.rglob('*')if f.is_file() and f!=R/'final.json']+list((ROOT/'tests/gpt5').glob('p4712_*.py'))
    write(R/'final.json',{str(f.relative_to(ROOT)):sha(f)for f in sorted(files)})
    old.verify(R/'final.json')
    print(len(files),sum(f.stat().st_size for f in files),'bytes',len(results)*N,'cases')
if __name__=='__main__':finish()
