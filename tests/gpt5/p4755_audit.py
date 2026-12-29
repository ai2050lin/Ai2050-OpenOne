"""CPU replay on the frozen folds, candidate endpoints, raw inputs, and failed-first-run overlap."""
from p4755_score import *
from p4755_predict import forecast
def audit(k,fp):
    d=R/k
    for f,h in read(d/'done.json').items():assert sha(d/f)==h,f
    assert read(d/'plan.json')['seal']==sha(R/'seal.json')
    assert read(d/'locked.json')['sha']==sha(d/'prediction.npz')
    assert (d/'locked.json').stat().st_mtime_ns<(d/'continued.npz').stat().st_mtime_ns
    doc=read(R/(k+'.json'));rows=read(R/'rows.json')
    assert doc['arms']==ARMS and doc['full']==FULL and len(rows)==3584
    tok=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
    f,gl,co,p=[dict(np.load(d/(name+'.npz')))for name in ['output','gloss','continued','prediction']]
    for pack in (f,gl,co,p):assert all(np.isfinite(a).all()for a in pack.values())
    for i,r in enumerate(rows):
        j=doc['rows'][i];prompt=tok.encode(r['text']).ids;whole=tok.encode(r['text']+r['answer']).ids
        assert j['end']==len(prompt)-1 and prompt+j['suffix']==whole and j['ids']==prompt+j['suffix'][:-1]
        t=json.loads(next(fp));assert (t['id'],t['model'],t['text'],t['answer'])==(i,k,r['text'],r['answer'])
        if i<N:np.testing.assert_array_equal(t['KL'],f['kl'][:,i])
        if i<E:
            assert r['text']==rows[N+i]['text'] and r['gold']==r['cand']+i%2
            assert j['R']==doc['rows'][i^1]['I']
            assert sorted(prompt)==sorted(doc['rows'][i^1]['ids'][:len(prompt)])
        if j['suffix']:
            assert j['suffix']==gl['target'][i,gl['mask'][i]].tolist()
            assert abs(t['mean']-sum(t['lp'])/len(j['suffix']))<1.e-6
    ids=np.r_[BASE,BASE+N]
    for field in ['target','mask']:np.testing.assert_array_equal(co[field],gl[field][ids])
    replay=float(abs(co['lp'][0]-gl['lp'][0,ids]).max())
    first=int((gl['first'][0,:E,0]!=gl['first'][0,N:N+E,0]).sum())
    peak=read(d/'audit.json')['peak']
    assert replay<.03 and first==0 and peak<.03,(replay,first,peak)
    assert np.array_equal(f['tokens'][0,:,0],f['tokens'][-1,:,0])
    energy=np.load(d/'energy.npy')
    diff=float((abs(energy[1]-energy[0])/(1.+energy[0])).max());assert diff<.0001
    result=read(R/(k+'_score.json'))
    v=gl['lp'][0].astype(float).sum(1)/gl['mask'].sum(1).clip(min=1)
    hit=[v[i]>v[N+i] and v[i+1]<v[N+i+1] for i in range(0,E,2)]
    assert sum(hit)==result['natural']['paired']
    dif=[]
    for idx,j in enumerate(FULL):
        g=[]
        for i in range(len(BASE)):
            a,b=[co['lp'][idx,q,co['mask'][q]].astype(float).mean()for q in (i,i+len(BASE))]
            g.append((a-b)*(-1)**i)
        dif.append(abs(np.mean(g)-result['full']['avg'][idx]))
    assert max(dif)<1.e-7
    np.testing.assert_allclose(f['kl'][:,:E].astype(float).mean(1),result['tests']['sense']['kl'],atol=1.e-9)
    h=np.load(d/'h14.npy',mmap_mode='r');e=[]
    z=np.load(d/'routed.npy',mmap_mode='r');sl=doc['groups']['big']
    clean=z[0][:,sl];bad=z[3][:,sl]
    for task in range(5):
        ids=np.arange(E) if task==4 else np.arange(E+task,N,4)
        for fold in [0,1]:
            mask=np.array([rows[i]['f']%2==fold for i in ids])
            te=ids[mask];tr=ids[~mask]
            assert set(rows[i]['f']for i in tr).isdisjoint(rows[i]['f'] for i in te)
            X=[*h[:,tr],p['receiver'][tr]];Y=[*h[:,te],p['receiver'][te]]
            y=np.hstack([clean[tr],clean[tr]-bad[tr],p['oracle'][tr],p['teacherLocal'][tr]]).astype(float)
            est=forecast(X,y,Y)
            expected=np.hstack([*p['pred'][2:5,te],p['local'][te]])
            e.append(float(abs(est-expected).max()))
    assert max(e)<.0001,e
    ret=dict(peak=peak,firstMismatch=first,replay=replay,energy=diff,predError=max(e),scoreError=float(max(dif)),n=len(rows),paired=int(sum(hit)))
    if k=='qwen':
        fail=R/'qwen_failed'
        if (fail/'gloss.npz').exists():
            ret['recoveryLP']=float(abs(np.load(fail/'gloss.npz')['lp']-gl['lp']).max())
            ret['recoveryPred']=float(abs(np.load(fail/'prediction.npz')['pred']-p['pred']).max())
            assert ret['recoveryLP']<.03 and ret['recoveryPred']<.0001
    print(k,ret,flush=True)
    return ret
if __name__=='__main__':
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    assert read(R/'recovery.json')['Hash'].lower()==sha(src/'p4755_retry.py')
    with (R/'case_results.jsonl').open(encoding='utf8')as fp:
        res={k:audit(k,fp)for k in MODELS}
        assert not fp.readline()
    write(R/'audit.json',res)
