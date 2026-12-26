from p4643_base import *
from p4642_score import centre,cos,effects
def local(tag):
    check_write(W,1<<22)
    p=verified(tag[0]+'map1');z=np.load(p/'design.npz')
    t0=read(A/'panel.json');r=[t0[i]for i in z['test']]
    n=len(r);rows=np.arange(n);F=np.asarray([o['group']for o in r])
    a=np.load(W/(tag+'_items.npz'));ii=a['ii'];pk=a['pk'];d=a['d'];b=a['b']
    L=np.bincount(ii);end=np.cumsum(L)-1;start=end+1-L
    norm=(d*d).sum(1);share=norm[pk]/np.bincount(ii,norm)
    pre=np.load(p/'forecast.npz');h=pre['h14_d'][np.isin(z['ii'],z['test'])]
    loc=np.array([j+(h[j:j+l]**2).sum(1).argmax() for j,l in zip(start,L)])
    def control(o):
        name=o['name'];n0=len(name.split()[0])
        if not name[0].isupper():return 0
        return o[tag]['end']-o[tag]['start']-len(tok.encode(name[:n0],add_special_tokens=False).ids)
    tok=Tokenizer.from_file(str((Q if tag=='qwen'else G)/'tokenizer.json'))
    case=end-np.array([control(o) for o in r])
    assert (case>=start).all()
    oldY=np.load(A/('qmap1/y.npy'if tag=='qwen'else'gextra1/y.npy'))
    expect=effects(oldY)[:,1:]
    m=np.full((len(ii),4),-.75);m[end,0]=.75;m[start,1]=.75
    for i,o in enumerate(r):
        m[end[i]+1-o[tag]['k']:end[i]+1,2]=.75
        m[start[i]+np.asarray(o[tag]['random']),3]=.75
    truth=oldY.argmax(2);flip=truth[:,1:]!=truth[:,:1]
    def assess(u):
        score=(b[:,None]+u).argmax(2)
        hits=((score==truth[:,1:])&flip).sum(0);fp=((score!=truth[:,:1])&~flip).sum(0)
        err=((expect-u)**2).sum(2);base=(expect**2).sum(2)
        return dict(gain=[interval(cluster(F,x-y),cluster(F,x))for x,y in zip(base.T,err.T)],hit=hits.tolist(),fp=fp.tolist(),reverse=int(sum(cos(u[::2,0],u[1::2,0])<0)))
    out=dict(median=float(np.median(share)),mean=ci34(F,share),above90=int(sum(share>.9)),byLoc={})
    for k,v in dict(best=pk,h14=loc,last=end,case=case).items():
        rec=assess(m[v,:,None]*d[v,None])
        rec.update(count=int(sum(v==pk)),accuracy=ci34(F,v==pk),mass=ci34(F,norm[v]/np.bincount(ii,norm)))
        out['byLoc'][k]=rec
    out['caseComparison']=ci34(F,(pk==loc)*1.-(pk==case))
    out['earlyPeak']=assess(m[loc,:,None]*h[loc,None])
    out['earlySum']=assess(np.add.reduceat(m[:,:,None]*h[:,None,:],start,axis=0))
    out['calibrated']=assess(m[loc,:,None]/m[loc,0,None,None]*expect[:,0,None,:])
    out['all']=assess(np.add.reduceat(m[:,:,None]*d[:,None,:],start,axis=0))
    out['prefix']={}
    pos=np.searchsorted(z['test'],z['donors'][:,:2]);i,j=pos.T
    val=z['sel'][z['test']]
    prefix=[v[tag]['ids'][:k+1]for k,v in zip(val,r)]
    tie=np.array([prefix[u^1]==prefix[v]for u,v in pos])
    good=b.argmax(1)==np.array([u['gold']for u in r]);elig=good&good[rows^1]
    same=z['donors'][:,2]==1;keep=same&elig[i]&elig[j]
    rr=centre(np.load(p/'rescue.npy').astype(float));err=((rr-b[i,None])**2).sum(2)
    hole=norm[a['sel'][i]]
    for key,take in dict(same=same,eligible=keep,other=~same).items():
        u=take&~tie;f=F[i[u]]
        v=take&tie
        out['prefix'][key]=dict(total=int(take.sum()),ties=int(v.sum()),tieMax=float(abs(rr[v,1]-rr[v,2]).max(initial=0)),n=int(sum(u)),families=len(set(f)))
        if len(set(f))>=2:
            out['prefix'][key].update(gain=interval(cluster(f,err[u,2]-err[u,1]),cluster(f,hole[u])),win=ci34(f,err[u,1]<err[u,2]))
    write(W/(tag+'_local.json'),out)
    print(out['median'],out['byLoc']['h14'],out['prefix']['eligible'])
if __name__=='__main__':local(sys.argv[1])

