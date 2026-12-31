"""Reconstruct geometry in double precision and check temporal exclusions, agreement and identities."""
from p4761_score import *
def audit(k):
    d=R/k;doc=read(R/f'{k}.json');tk=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
    assert read(d/'plan.json')['seal']==sha(R/'seal.json') and doc['model']==describe(k) and doc['arms']==A
    for key,h in read(d/'done.json').items():assert sha(d/key)==h,key
    raw=read(d/'audit.json');assert raw['peak']<.03 and len(raw['checks'])==doc['model']['blocks']-8
    h=np.load(d/'h8.npy').astype(float);i=np.arange(N);z=h[N:].reshape(N,3,2,-1);delta=h[i^1]-h[i]
    e=np.load(d/'edits.npz');basis=e['basis'].astype(float);w=e['donors'].astype(float)
    z=z[:,:,0]-z[:,:,1]
    close=lambda x,y:np.testing.assert_allclose(x,y,atol=1.e-5,rtol=1.e-5)
    close(e['delta'],delta);close(w[:3],(z-z[i^1]).transpose(1,0,2))
    fn=lambda x:np.linalg.norm(x,axis=-1)
    close(unit(basis),unit(w-dot(w,unit(delta))[...,None]*unit(delta)))
    err=max(float(np.abs(fn(a*delta/2+b*basis)/fn(delta)-(.25+.75*b*b)**.5).max())for a in [-1,1]for b in [1.,.1])
    assert err<1e-4
    f,lp,m,first=arrays(k)
    assert np.isfinite(lp).all() and (lp<=0).all()
    replay=float(abs(lp[0]-lp[-1]).max());assert replay<.03
    for a in '0KVB':
        ids=[A.index('p'+a+'g'+b)for b in '0KVB']
        assert (f['first'][ids]==f['first'][ids[0]]).all()
        close(first[ids]-first[ids[0]],0)
    rawgen=np.asarray(read(d/'free.json')['tokens'])
    assert rawgen.shape==(9*N,8)
    assert np.array_equal(rawgen[:,0],np.concatenate([f['first'][a,idx,0]for a,idx in free]))
    assert read(R/'rows.json')==rows()
    eq=[];q=len(doc['rows'][0]['ids'])-1
    for r,a in zip(rows(),doc['rows']):
        i=r['i'];ids=tk.encode(r['text']).ids
        assert ids==a['ids'] and tk.decode(ids[-2:-1]).strip()==r['word']
        assert [tk.encode(v).ids for v in r['contexts']]==a['ds']
        assert not set(ids[-7:-5])&set(a['ds'][0][-7:-5])
        if len(set(map(len,a['ds'])))==1:eq.append(i)
        for j,definition in enumerate(r['defs']):
            wids=a['defs'][j];l=len(wids)
            assert tk.encode(r['text']+definition).ids==ids+wids
            assert f['tokens'][i*2+j,:l].tolist()==wids and f['mask'][i*2+j].sum()==l
            assert not lp[:,i,j,l:].any()
    same=[i for i in range(32)if 2*i in eq and 2*i+1 in eq]
    # Historical B rows use the exact text. Recheck all identical greedy tokens.
    old=read(prior60/'rows.json');ref=read(prior60/k/'free.json')['tokens'];pair=[]
    for r in rows()[64:]:
        i=next(o['i']for o in old if o['text']==r['text'])
        pair.append([i,r['i'],int((rawgen[r['i']]==ref[i]).all()),int((rawgen[r['i']+N]==ref[192+i//4*2+i%2]).all())])
    return dict(p=q-1,q=q,hs_peak=raw['peak'],replay_lp=replay,match=err,prompt_first_equal=True,same_length=same,old_replay=pair)
if __name__=='__main__':
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    out={}
    for k in MODELS:
        a=out[k]=audit(k)
        print(k,a['match'],a['replay_lp'],len(a['same_length']),np.asarray(a['old_replay'])[:,2:].sum(0))
    write(R/'audit.json',out)
