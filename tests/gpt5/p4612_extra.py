"""Pair- and family-weighted analysis for normalized and direct transfers."""
from p4612_score import *
def aliases():
    d=valid('alias1');doc=read(d/'check.json')
    xs=read(A/'panel.json');meta=[xs['pairs'][i]for i in doc['pairs']]
    fam=np.array([p['family']for p in meta]);gold=np.array([p['gold']for p in meta]);lab=np.array([p['new']for p in meta])
    z=np.load(d/'data.npz');x=z['scores']
    obs=z['att'].astype(float)
    ok=(x[0,:,:,:,0].argmax(-1)==gold[:,None,None]).all((1,2))
    no=[];same=[];forms=[]
    for p in meta:
        a,b=p['ab']
        tokens=[u['token'][0] for u in [a,b]]+[u['token'][1]for u in [a,b]]
        same.append(len(set(map(len,tokens)))==1)
        no.append(not ((set(tokens[0])|set(tokens[1]))&(set(tokens[2])|set(tokens[3]))))
        def bow(x,y):return len(set(x)&set(y))/len(set(x+y))
        forms.append((bow(tokens[0],tokens[2])+bow(tokens[1],tokens[3])-bow(tokens[1],tokens[2])-bow(tokens[0],tokens[3]))/2)
    # Directional m deltas. A and B in each form are treated separately.
    val=cd(x,lab[:,None,None,None])
    avg=val.mean(-2)
    delta=val-val[:1]
    err=np.sqrt((delta**2).sum(-1).mean(-1))
    # distances for the two possible matches, both forms identical in reverse
    def dist(v):
        x=v[:,0];y=v[:,1]
        return np.sqrt(((x-y[:,::-1])**2).mean((1,2,3)))-np.sqrt(((x-y)**2).mean((1,2,3)))
    geo=dist(obs)
    def describe(mask):
        def s(x):return stat(x[mask],fam[mask])
        def dmean(y):return s(y)['avg']
        obj=dict(count=int(mask.sum()),n=len(set(fam[mask])),gap=s(avg[3,:,:,1]-avg[4,:,:,1]),correctVsWrong=s(err[4]-err[3]),
             normGap=s(avg[5,:,:,1]-avg[6,:,:,1]),cal=s(avg[0,:,:,1]-avg[2,:,:,1]),form=s(np.array(forms)),geo=s(geo))
        if mask.sum():
            obj['levels']={k:dmean(avg[j])for j,k in enumerate(doc['names'])}
            winners=x[:,:,:,:,0].argmax(-1)[:,mask]
            obj['flips']=(winners!=winners[:1]).sum((1,3)).tolist()
        return obj
    out={k:describe(mask)for k,mask in [('all',np.ones_like(ok)),('pass',ok),('equal',np.array(same)),('equalPass',ok&same),('noSharedPass',ok&no)]}
    out.update(ok=ok.tolist(),same=same,no=no)
    np.savez(B/'alias_detail.npz',values=val,dist=geo,err=err)
    write(B/'alias.json',out)
    for k in ['all','pass','equal','equalPass','noSharedPass']:
        y=out[k];print(k,y['count'],y['n'],y['gap'])
    print(out['pass']['geo'],out['pass']['correctVsWrong'],out['pass']['cal'])
def ablate():
    d=valid('ablate1')
    z=np.load(d/'data.npz')['scores']
    meta=read(d/'info.json')
    pairs=[q['pairs'][i]for i in meta['ids']]
    new=np.array([p['new']for p in pairs]);old=np.array([p['gold']for p in pairs])
    healthy=z[0,:,:,:,0].argmax(-1)
    good=(healthy==old[:,None]).all((0,2))
    v=cd(z,new[:,None,None]).mean((1,3))
    vals=v[1:9]
    phi=np.zeros((3,*v.shape[1:]))
    for k in range(3):
        for i in range(8):
            if i&(1<<k):continue
            phi[k]+=(vals[i+(1<<k)]-vals[i])/(6 if i.bit_count()==1 else 3)
    assert np.max(abs(phi.sum(0)-vals[7]+vals[0]))<1e-10
    result={}
    for t,mask in [('all',np.ones_like(good)),('ok',good)]:
        result[t]=dict(restore=stat((vals[7]-vals[0])[mask]),parts=stat(phi[:,mask].transpose(1,0,2),alpha=.05/3),arms={
            k:dict(CD=v[i,mask].mean(0).tolist(),flips=int((z[i,:,:,:,0].argmax(-1)[:,mask]!=healthy[:,mask]).sum())) for i,k in enumerate(meta['arms'])})
    print(result['ok'])
    write(B/'ablate.json',result)
if __name__=='__main__':
    check_write(B,1<<22)
    if sys.argv[1]=='alias':aliases()
    else:ablate()
