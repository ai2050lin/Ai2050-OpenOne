"""Offline read-only arithmetic check using 55 gaps, explicit token and panel checks."""
from p4700_panel import *
import json
def pairwise(x):
    return np.stack([x[:,j]-x[:,k]for j in range(11)for k in range(j+1,11)],1).astype(float)
def check(tag):
    out=R/tag[0];doc=read(R/f'{tag}.json')
    assert doc['model']==describe(tag)
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    plan=read(out/'plan.json')
    assert plan['seal']==sha(R/'seal.json')
    for file,digest in read(out/'done.json').items():assert sha(out/file)==digest
    lock=read(out/'sealed.json')
    assert not 'arms.npz' in lock['hashes']
    for file,digest in lock['hashes'].items():assert sha(out/file)==digest
    log=(out/'progress.log').read_text('utf8')
    assert log.index(' B13 ')<log.index(' locked ')<log.index(' B14 ')<log.index(' complete ')
    assert max(read(out/'audit.json')['errors'].values())<.005
    a=np.load(out/'arms.npz');b=np.load(out/'blind.npz')
    assert all(np.isfinite(a[k]).all()for k in a.files)
    for k in b.files:
        if not k.endswith('_55'):np.testing.assert_allclose(pairwise(b[k]),b[k+'_55'],atol=1e-7)
    rows=doc['rows'];g=read(R/'groups.json')
    seen=set()
    for fld in [old98,base97,history,prev,train]:
        seen.update(r['word']for r in read(fld/'qwen.json')['rows'])
    seen.update(a0['word'] for f in ['known','new'] for a0 in read(prior/f'qwen_{f}.json'))
    assert seen.isdisjoint(r['word']for r in rows)
    assert len({r['word']for r in rows})==len(g)*4
    assert len({tuple(r['ids'][-4:])for r in rows+doc['cal']})==1
    assert all(tok.encode(r['text']).ids==r['ids']for r in rows+doc['cal'])
    for i,r in enumerate(rows):
        assert (r['frame'] in (0,1,6,7))==r['first']
        assert r['quartet']==i//32 and r['word']==g[i//32]['words'][i%4]
        assert doc['edges'][i]==[i,i^1]
        for k in (1,2,3):
            other=rows[i^k]
            assert set(r['ids'][r['lo']:r['hi']]).isdisjoint(other['ids'][other['lo']:other['hi']])
            assert r['ids'][:r['lo']]+r['ids'][r['hi']:]==other['ids'][:other['lo']]+other['ids'][other['hi']:]
        for k in (4,8,12,16,24):
            assert rows[i^k]['word']==r['word'] and len(rows[i^k]['ids'])==len(r['ids'])
    stats=read(R/f'{tag}_stats.json')
    truth=pairwise(a['base'].astype(float))
    same=np.array([r['first'] for r in rows])
    diff=truth[np.arange(len(rows))^8]-truth
    for label,values in stats['causal']['transfer'].items():
        if label+'_base' not in a:continue
        drift=pairwise(a[label+'_base'].astype(float))-truth
        assert abs(np.sum(diff*drift)/np.sum(diff*diff)-values[0])<1e-7
    cal=np.argmax(a['cal'],1);orig=np.argmax(a['base'],1)
    for key,test in [('focal',same),('anchor',~same)]:
        part=stats[key];gg=stats['causal']['gate'][key]
        i=np.flatnonzero(test)
        u,v=cal[5*(i//32)+i%4],cal[5*(i//32)+4]
        if key=='anchor':u,v=v,u
        assert gg['correct']==int(((orig[i]==u)&(u!=v)).sum())
        assert gg['wrong']==int(((orig[i]==v)&(u!=v)).sum())
        scores={'all':[0]*6,'low':[0]*6};errors=[];strength=[];count=0
        for k,name in enumerate(['dynamic','donor2','donor3'],1):
            j=i^k
            actual=a[name][i].astype(float);estimate=b['joint'+str(k)][i]
            errors.append(abs(pairwise(actual)-pairwise(estimate)))
            strength.append(np.abs(np.linalg.norm(pairwise(actual)-truth[j],axis=1)-np.linalg.norm(pairwise(estimate)-pairwise(b['jointBase'][j]),axis=1))/np.sqrt(11))
            for r,(t,s)in enumerate(zip(i,j)):
                w=[np.argmax(z)for z in (a['base'][t],a['base'][s],actual[r],b['jointBase'][t],b['jointBase'][s],estimate[r])]
                p,q,h,l,m,z=w
                real=len(set(w[:3]))==3;signal=len(set(w[3:]))==3
                ordered=sorted(map(float,a['base'][s]))
                low=ordered[-1]-ordered[-2]<=1
                count+=int(low)
                for typ in (['all','low'] if low else ['all']):
                    for col,ok in enumerate((p!=h,p!=h and p==l and h==z,real,real and signal,signal and not real,real and w[:3]==w[3:])):
                        scores[typ][col]+=int(ok)
        assert count==part['low']
        assert abs(np.mean(errors)-part['methods']['joint']['mae'])<1e-7
        assert abs(np.mean(strength)-part['normMAE'])<1e-7
        for typ,res in scores.items():
            assert res==[part['methods']['joint'][typ][k]for k in ['changes','strict','third','thirdTP','thirdFP','thirdExact']]
    file=R/'case_results.jsonl'
    if not file.exists():file=R/f'{tag}_cases.jsonl'
    cases=[rec for x in file.read_text('utf8').splitlines() if (rec:=json.loads(x))['model']==tag]
    assert len(set((r['row'],r['donor'])for r in cases))==len(rows)*3
    matrix=np.load(R/f'{tag}_matrix.npz')
    for k,code in enumerate(['base','dynamic','donor2','donor3']):
        idx=np.arange(len(rows))
        raw=matrix['observed'][idx//32,idx//4%8,idx%4,(idx%4)^k]
        np.testing.assert_allclose(pairwise(raw),pairwise(a[code].astype(float)),atol=1e-7)
    if (R/f'{tag}_relay.json').exists():
        rel=R/('relay_'+tag[0])
        assert read(rel/'audit.json')['relaySeal']==sha(R/'relay_seal.json')
        assert max(read(rel/'audit.json')['errors'].values())<.005
        for file,digest in read(rel/'done.json').items():assert sha(rel/file)==digest
        q=np.load(rel/'arms.npz')
        y=pairwise(q['base'].astype(float))
        z=y[np.arange(len(y))^4]-y
        for key,val in read(R/f'{tag}_relay.json')['effects'].items():
            diff=pairwise(q[key].astype(float))-y
            assert abs(val['p'][0]-(diff*z).sum()/(z*z).sum())<1e-7
            assert abs(val['R'][0]-1+((diff-z)**2).sum()/(z*z).sum())<1e-7
    print(tag,'PASS',len(rows),len(cases),lock['time'],log.splitlines()[-1],flush=True)
if __name__=='__main__':
    if (R/'final.json').exists():old.verify(R/'final.json')
    old.verify(R/'seal.json')
    old.verify(R/'relay_seal.json')
    for tag in sys.argv[1:]or MODELS:check(tag)
