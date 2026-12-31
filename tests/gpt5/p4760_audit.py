"""Verify full phrase scores, positions, replacement identity, norm and replay, and log each prompt."""
from p4760_score import *
from p4760_blind import fragments
def check(k,fp):
    d=R/k
    assert read(d/'plan.json')['seal']==sha(R/'seal.json')
    for key,val in read(d/'done.json').items():assert sha(d/key)==val,key
    desc=read(R/f'{k}.json')
    assert desc['model']==describe(k) and desc['arms']==A
    audit=read(d/'audit.json');assert audit['peak']<.03
    f,lp,m=phrases(k)
    err=float(abs(lp[0]-lp[11]).max());assert err<.03
    tk=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
    h=np.load(d/'h8.npy');v=h[:N,1];w=h[N:,1];i=np.arange(N)
    ed=np.load(d/'edits.npz');e=ed['delta']
    def eq(x,y):np.testing.assert_allclose(x,y,atol=1.e-5,rtol=1.e-5)
    def length(z):return np.linalg.norm(z.astype(float),axis=-1)
    def equal(x,y):return x*(length(y)/length(x))[:,None]
    delta=v[i^1]-v
    eq(e[1],delta);eq(ed['last'],h[i^1,2]-h[:N,2])
    for a in (2,5,10):eq(e[a],0)
    for a in (3,4,11):eq(e[a],delta)
    eq(e[6]-delta,equal(-delta[i^2],delta));eq(e[7]-delta,equal(w-w[i^1],delta));eq(e[8],equal(w-v,delta))
    rel=max(float(abs(length(z)/length(delta)-1).max())for z in [e[6]-delta,e[7]-delta,e[8],e[9]])
    assert rel<1.e-4
    assert len(audit['checks'])==desc['model']['blocks']-8
    trace(k)
    freeText=fragments(k);raw=read(d/'free.json')['tokens']
    assert np.array_equal(np.array(raw)[:,0],np.concatenate([f['first'][a,ii,0] for a,ii in free]))
    assert rows()==read(R/'rows.json')
    for i,(row,mt)in enumerate(zip(rows(),desc['rows'])):
        ids=tk.encode(row['text']).ids
        assert ids==mt['ids'] and tk.decode(ids[-2:-1]).strip()==row['word']
        assert tk.encode(row['control']).ids==mt['cc']
        for other in (2,3):
            assert not set(ids[-7:-5])&set(desc['rows'][i^other]['ids'][-7:-5])
        scores=[]
        for a,phr in enumerate(row['defs']):
            words=tk.encode(row['text']+phr).ids
            assert words==ids+mt['defs'][a]
            p=2*i+a;n=len(mt['defs'][a])
            assert f['mask'][p].sum()==n and f['tokens'][p,:n].tolist()==mt['defs'][a]
            scores.append(lp[:,i,a,:n].sum(-1))
        eq(scores[0]-scores[1],m['full'][:,i])
        fp.write(json.dumps(dict(**row,model=k,tokens=mt,lp=lp[:,i].tolist(),m=m['full'][:,i].tolist(),
            top8=f['first'][:,i].tolist(),free=freeText[i],length=float(length(delta[i]))),ensure_ascii=False)+'\n')
    return dict(n=N,replay=audit['peak'],score=err,amplitude=rel,time=(d/'progress.log').read_text('utf8').splitlines()[-1])
if __name__=='__main__':
    for key,val in read(R/'seal.json').items():assert sha(ROOT/key)==val,key
    with (R/'case_results.jsonl').open('w',encoding='utf8')as f:
        result={k:check(k,f)for k in MODELS}
    write(R/'audit.json',result);print(result)
