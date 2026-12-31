"""Check inputs, frozen pairs, calibrated replay and interventions, numeric readback and primary CIs."""
from p4765_score import *
def audit(k,stream=None):
    x=Atlas(k);f=x.f;d=x.d;idx=x.ix;doc=x.doc
    for a,h in read(d/'done.json').items():assert sha(d/a)==h,a
    for a,h in read(R/'seal.json').items():assert sha(ROOT/a)==h,a
    plan=read(d/'plan.json');assert plan['seal']==sha(R/'seal.json')
    assert 'manual_seed(4765)'in (src/'p4765_run.py').read_text('utf8')
    frozen=read(d/'freeze.json')
    assert sha(d/'natural.npz')==frozen['sha']
    for z in ['model','target','ctrl','selected','control','arms']:assert doc[z]==read(previous/f'{k}.json')[z]
    assert match(x.rows,doc,x.nat['ids'][:,0],x.p)['pairs']==frozen['pairs']
    assert np.array_equal(f['ids'][:,0],f['ids'][:,1])
    assert np.max(abs(f['lp'][:,0]-f['lp'][:,1]))<1e-4
    assert np.array_equal(np.where(x.nat['ids'][:,0]!=x.base)[0],read(d/'audit.json')['topChanges'])
    top=f['ids'][:,:,0]
    assert np.all(f['rank'][x.hit]==1)
    assert np.all(f['runnerRank'][top==x.runner[:,None]]==1)
    assert np.all(f['rank']>=1)
    np.testing.assert_allclose(f['lp'][:,0]-f['alt'][:,0],f['logits'][:,0,0]-f['logits'][:,0,1],atol=5e-6)
    changed=np.flatnonzero(x.good)
    assert len({tuple(doc['seq'][i])for i in changed})==len(changed)
    err=0;upcheck={}
    for layer,b in x.raw.items():
        g=b['gate'].astype(float);g=g/(1+np.exp(-g));z=g*b['up']
        np.testing.assert_allclose(z,b['z'],rtol=1e-4,atol=1e-4)
        err=max(err,float(abs(z-b['z']).max()))
        a=b['applied']
        assert not a[2].any() and np.array_equal(a[0],b['z'][0])
        if x.q:
            for n,arm in [('up','both'),('gate','both'),('ctrlUp','both'),('mlpUp','mlps'),('headUp','heads')]:
                delta=max(float(abs(b[p][idx(n)]-b[p][idx(arm)]).max())for p in ('up','gate'))
                assert delta<.002;upcheck[n]=delta
                if n=='ctrlUp':
                    v=b['ctrlGate'][idx(n)].astype(float)
                    np.testing.assert_allclose(v/(1+np.exp(-v))*b['ctrlUp'][0],b['ctrlApplied'][idx(n)],rtol=1e-4,atol=1e-4)
                else:
                    m=idx(n)
                    np.testing.assert_allclose(a[m],g[0 if n=='gate'else m]*b['up'][m if n=='gate'else 0],rtol=1e-4,atol=1e-4)
            np.testing.assert_array_equal(a[idx('restore')],a[0])
            for j in range(3):assert not a[idx('u'+str(j)),:,j].any()
            v=dict(np.load(d/'sources.npz'))
            terms=['entry']+[f'B{l}_attention'for l in range(29,35)]+[f'B{l}_mlp'for l in range(29,34)]
            r=sum(v[a].astype(float)for a in terms)*v['B34_scale']
            upcheck['upError']=float(abs(r-b['up'][0]).max())
            assert upcheck['upError']<.003
        else:assert not a[idx('early'if int(layer)<(37 if k=='glm'else 31)else 'late')].any()
    for i,r in enumerate(x.rows):
        seq=x.tk.encode(r['text']).ids;assert seq==doc['seq'][i]
        for key,ids in [('answer',x.ref),('other',x.alt)]:
            if key not in r:continue
            tok=x.tk.encode(r['text']+' '+r[key]).ids
            assert tok[:len(seq)]==seq and tok[len(seq)]==ids[i]
            if r['task']!='natural':assert len(tok)==len(seq)+1
        if stream:assert x.case(i)==json.loads(next(stream))
    rep=read(R/f'{k}_report.json')
    for name,uv in x.pairs.items():
        assert len(uv)==rep['pairs'][name]['n']
        assert len(np.unique(uv))==uv.size
        for a,b in uv:
            i,j=doc['seq'][a],doc['seq'][b]
            assert len(i)==len(j)and i[-1]==j[-1]and abs(x.p[a]-x.p[b])<=.05 and x.base[a]==x.base[b]
            if name.endswith('Role'):assert x.rows[a]['family']==x.rows[b]['family'] and x.ref[a]==x.alt[b]
            else:assert x.hit[a,0]and not x.hit[b,0]
            if name.startswith('word'):assert x.frame[a]==x.frame[b]and x.order[a]==x.order[b]
    def recompute(y,unit,target):
        groups=sorted(set(unit));arr=np.asarray([y[unit==v].mean() for v in groups])
        n=len(arr);w=np.random.default_rng(4765).multinomial(n,[1/n]*n,4000)/n
        np.testing.assert_allclose([arr.mean(),*np.percentile(w@arr,[2.5,97.5])],target,atol=1e-6)
    if k=='qwen':
        u=np.flatnonzero((x.task=='color')&x.hit[:,0]&x.good)
        for a,b,name in [('up','both','upGain'),('clean','both','damage'),('bothCtrl','both','specific'),('up','gate','upGate'),('up','ctrlUp','upCtrl')]:
            recompute(f['lp'][u,idx(a)].astype(float)-f['lp'][u,idx(b)],x.cl[u],rep['full']['color1']['ci'][name])
    if k=='glm':
        for a,u in zip(['first','second'],x.pairs['natural'].T):
            if not len(u):continue
            for name,v in [('gap',f['lp'].astype(float)-f['alt']),('entropy',f['entropy'].astype(float))]:
                for h,j in [('',0),('Ctrl',3)]:recompute(v[u,2]-v[u,j],np.arange(len(u)),rep['pairs']['natural'][a]['ci'][name+h])
    if k=='llama':
        u,v=x.pairs['wordRole'].T
        if len(u):
            for h,j in [('',0),('Ctrl',3)]:
                recompute((f['ref'][u,2].astype(float)-f['ref'][u,j])-(f['literal'][v,2].astype(float)-f['literal'][v,j]),x.cl[u],rep['pairs']['wordRole']['difference']['copy'+h])
    out=dict(rows=N,arms=len(x.arms),good=len(changed),seedActual=4765,seedWritten=plan['seed'],replay=read(d/'audit.json'),up=upcheck,productError=err,readback=stream is not None)
    print(k,out,flush=True);return out
if __name__=='__main__':
    if len(sys.argv)>1:audit(sys.argv[1])
    else:
        with (R/'case_results.jsonl').open(encoding='utf8')as z:
            result={k:audit(k,z)for k in MODELS};assert not z.read()
        write(R/'audit.json',result)
