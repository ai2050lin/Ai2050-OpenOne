from p4648_base import *
from p4648_model import solve_nodes

def stats(tag):
    check_write(X, 1 << 25)
    path=valid48(tag)
    anchor=np.load(path/'anchors.npz')
    assert sha(path/'anchors.npz')==read(path/'lock.json')['anchors']
    pred=np.load(path/'pred.npz')
    truth=np.load(path/'test.npz')
    panel=read(X/'panel.json')
    rows,groups=panel['rows'],panel['groups']
    chords,tree=pred['chords'],pred['tree']
    assert np.array_equal(chords,np.array([e for g in groups for e in g['chords']]))
    assert np.array_equal(tree,np.array([e for g in groups for e in g['tree']]))
    a,b=chords[:,:2].T
    fam=np.array([rows[i]['family'] for i in a])
    gold=np.array([[rows[i]['gold'],rows[j]['gold']] for i,j in zip(a,b)])
    both=np.ones(len(a),dtype=bool)
    obs={}
    for form in ['D','E']:
        v=centre(truth[form].astype(float))
        nat=v[:,:,0]
        both&=(nat.argmax(2)==gold).all(1)
        d=v[:,:,1:]-nat[:,:,None]
        o=(d[:,0]-d[:,1])/2
        obs[form]=(nat,d,o)
    old=verified45(tag[0]+'map1')
    index=np.load(old/'index.npz')
    scores=np.load(old/'test.npy')[:,0]
    prior={}
    for i,y in zip(index['pairs'][index['test'],0],scores):
        prior[int(i)]=y
    d_obs=obs['D'][0]
    verify=max(np.max(abs(d_obs[:,k]-centre(np.stack([prior[i] for i in ids]))))for ids,k in [(a,0),(b,1)])
    assert verify<.002
    observed=anchor['tree_D']
    dif=(observed[:,0,:, :]-observed[:,0,:1,:])-(observed[:,1,:,:]-observed[:,1,:1,:])
    paths={}
    old_d=anchor['old_d']
    odd=lambda y: (centre(y[:,0,1]-y[:,0,0])-centre(y[:,1,1]-y[:,1,0]))/2
    for tag0,data in [('zd',old_d),('ze',anchor['tree_E']),('wrong',observed[:,:,[0,1]]),('sign',observed[:,:,[0,2]])]:
        state=solve_nodes(tree,odd(data),groups,len(rows))
        assert np.max(abs(state-pred[tag0]))<1e-11
        assert np.max(abs(state[tree[:,1]]-state[tree[:,0]]-odd(data)))<1e-10
        paths[tag0]=state[b]-state[a]
    assert max(abs(centre(dif[:,1])/2-(pred['wrong'][tree[:,1]]-pred['wrong'][tree[:,0]])).ravel())<1e-5
    def gain(y,hat,f=fam):
        return ratio(f,sq(y)-sq(y-hat),sq(y))
    def directed(hat):
        return np.stack([hat,-hat],axis=1)
    def boundary(base,d,true_base,true_d):
        old=true_base.argmax(2)
        new=(true_base+true_d).argmax(2)
        start=base.argmax(2)
        end=(base+d).argmax(2)
        changed=new!=old
        pred_changed=start!=end
        win=np.eye(11)[old]
        lead=lambda z: (z*win).sum(2)[:,:,None]-z
        norm=np.array([10,10])
        pre=lead(base-true_base)
        post=lead(base+d-true_base-true_d)
        return dict(hits=int((changed&(start==old)&(end==new)).sum()),flips=int(changed.sum()),
          fp=int((pred_changed&~changed).sum()),start=int((start==old).sum()),finish=int((end==new).sum()),
          preMAE=ci34(fam,(abs(pre).sum(2)/norm).mean(1)),postMAE=ci34(fam,(abs(post).sum(2)/norm).mean(1)),
          naturalMAE=ci34(fam,abs(np.diff(np.sort(base,axis=2)[:,:,-2:],axis=2).squeeze(2)-np.diff(np.sort(true_base,axis=2)[:,:,-2:],axis=2).squeeze(2)).mean(1)))
    out=dict(
        n=len(a),groups=len(groups),family=len(set(fam)),species=len(set(a)|set(b)),
        knownDiff=int((both&(gold[:,0]!=gold[:,1])).sum()),knownDiffFamilies=len(set(fam[both&(gold[:,0]!=gold[:,1])])),
        knownSame=int((both&(gold[:,0]==gold[:,1])).sum()),verify=verify)
    aliases=set(np.load(Y/(tag+'_items.npz'))['i'][np.load(Y/(tag+'_items.npz'))['dual']])
    dual=both & np.isin(a,list(aliases)) & np.isin(b,list(aliases))
    out['dualDiff']=int((dual&(gold[:,0]!=gold[:,1])).sum())
    for form,(nat,d,o) in obs.items():
        keys=['zd','wrong','sign']if form=='D'else ['zd','ze']
        test_cases={k:o[:,m if form=='D' else 0] for m,k in enumerate(keys)}
        cache={}
        for key,y in test_cases.items():
            h=paths[key]
            cache[key]=dict(gain=gain(y,h),rms=float(np.sqrt(cluster(fam,sq(y)).mean()/11)))
        out[form]=dict(conditions=cache,naturalDifference=gain(o[:,0],(nat[:,1]-nat[:,0])@pred['linear']))
        if form=='D':
            actual=cluster(fam,sq(o[:,0]-paths['zd']))/cluster(fam,sq(o[:,0])).clip(1e-20)
            for m,key in enumerate(['wrong','sign'],1):
                other=cluster(fam,sq(o[:,m]-paths[key]))/cluster(fam,sq(o[:,m])).clip(1e-20)
                perf=other-actual
                out[form][key+'Contrast']=interval(perf,np.ones_like(perf))
        first_d=d[:,:,0]
        out[form]['conditionalBoundaryD']=boundary(nat,directed(paths['zd']),nat,first_d)
        out[form]['naturalMean']=boundary(np.broadcast_to(pred['mean'],nat.shape),np.zeros_like(first_d),nat,first_d)
        for key in ['char','h0','h8','h14','joint']:
            estimate=pred[form+'_'+key]
            h=estimate[:,3]-estimate[:,2]
            inc=directed(h)
            raw=estimate[:,:2]
            basis=np.broadcast_to(pred['mean'],nat.shape)
            out[form][key]=dict(odd=gain(o[:,0],h),
                natural=gain((nat-basis).reshape(len(a),-1),(raw-basis).reshape(len(a),-1)),
                naturalDiff=gain(nat[:,1]-nat[:,0],raw[:,1]-raw[:,0]),
                directed=gain(first_d.reshape(len(a),-1),inc.reshape(len(a),-1)),
                overChar=gain(o[:,0]-(pred[form+'_char'][:,3]-pred[form+'_char'][:,2]),h-(pred[form+'_char'][:,3]-pred[form+'_char'][:,2])),
                behavior=boundary(raw,inc,nat,first_d))
        for label, use in [('same',gold[:,0]==gold[:,1]),('different',gold[:,0]!=gold[:,1]),('knownDifferent',both&(gold[:,0]!=gold[:,1]))]:
            out[form][label]=dict(n=int(use.sum()),f=len(set(fam[use])),
                graph=gain(o[use,0],paths['zd'][use],fam[use]))
    write(X/(tag+'.json'),out)
    print(tag,out['n'],out['knownDiff'],out['D']['conditions'],out['E']['conditions'])
if __name__=='__main__':
    stats(sys.argv[1])

