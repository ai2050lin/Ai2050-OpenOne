from p4636_review import *
def main():
    check_write(H,1<<29)
    r=read(H/'design.json')['rows'];l=read(H/'lock.json');ids=l['ts'];rr=[r[i] for i in ids];q=Panel(rr)
    y=np.load(H/'causal1/y.npy').astype('d');f=y.argmax(-1);flip=f[0]!=f[1]
    assert len(set(o['id']for o in r))==733 and not set(r[i]['genus']for i in ids)&set(r[i]['genus']for i in l['tr'])
    obs=np.load(H/'test1/y.npy').astype('d')
    assert (f[:2]==obs.argmax(-1)).all()
    out={'interaction55':q.rms(pair(y[4]-y[2]-y[3]+y[1])),'normal55':q.rms(pair(y[1]-y[0]))}
    out['by_arm']=[dict(same=int(sum(flip&(w==f[1]))),back=int(sum(flip&(w==f[0]))),new=int(sum(~flip&(w!=f[0]))))for w in f]
    data=read(H/'guard.json');out['wide']=[]
    for i,h in enumerate(data['cases']):
        a,b=h['base'],h['edited']
        if h['eligible'] and b[0]==b[4]==1 and all(a[j]==b[j] for j in range(18) if j not in [0,1,4,5]):out['wide'].append(i)
    assert len(out['wide'])==data['arms']['protected']['qualified']['wide']
    z=np.load(H/'small1/check.npz');p=z['y'];g=z['pred'];u=p[:,0];w=p[:,2]
    tmp=((w-u)/.02)
    rate=np.linalg.norm(tmp[:,0,COL]-tmp[:,0,9,None]-g[:,0])/np.linalg.norm(g[:,0])
    out['teachDerivativeError']=float(rate)
    v=p[...,COL]-p[...,9,None];d=v-v[:,1:2]
    out['halfLeak']=data['arms']['half']['all']['medianLeak']
    out['medianLinearResidual']=np.median(np.abs(d[:,5,0]-g[:,0]).max(1)).item()
    # Decompose error of the 55 predicted intervention gaps for test objects.
    raw=np.load(H/'test1/V.npy')
    n=np.array([o['n'] for o in rr])
    grad=gradname(np.load(H/'test1/grad.npy',mmap_mode='r'),n)
    gp=np.load(H/'ghat.npy',mmap_mode='r')[ids];vp=np.load(H/'v.npz')['x14'][ids]
    actual=pair(obs[1]-obs[0]);pred=pair(deriv(gp,vp));real=pair(deriv(grad,raw));e=actual-pred
    terms=dict(grad=pair(deriv(grad-gp,.5*(raw+vp))),V=pair(deriv(.5*(grad+gp),raw-vp)),higher=actual-real)
    assert np.allclose(sum(terms.values()),e,atol=.0001)
    out['errorShare']={k:interval(q.agg(t*e),q.agg(e**2)) for k,t in terms.items()}
    out['marginMse']={}
    base=np.load(H/'base.npz')['x14'][ids];top=np.argsort(obs[0],axis=-1)[:,-2:]
    for key,x in dict(natural=base-obs[0],change=deriv(gp,vp)-(obs[1]-obs[0]),post=base+deriv(gp,vp)-obs[1]).items():
        gap=np.diff(np.take_along_axis(x,top,axis=1),axis=1)
        out['marginMse'][key]=q.rms(gap)
    write(H/'checks.json',out)
if __name__=='__main__':main()
