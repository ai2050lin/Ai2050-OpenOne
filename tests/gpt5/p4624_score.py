from p4624_base import *
def ci24(v):
    x=np.asarray(v).astype(float)
    if not x.size:return None
    v=x.reshape(len(x),-1).mean(1)
    b=np.random.default_rng(4624).integers(len(x),size=(8000,len(x)))
    return [float(v.mean()),*np.quantile(v[b].mean(1),[.025,.975]).tolist()]
def contrast(y):
    return (y[...,::2,:]-y[...,1::2,:])
def vectors(x):
    return x.reshape(*x.shape[:3],-1)
def mag(x):return np.einsum('...i,...i->...',x,x,dtype=np.float64)
def causal(q,ok,match,noover,same):
    # q [6,n,4,k]
    u=contrast(q);err=mag(u-u[0]);ref=mag(u[0])
    def group(sel):
        active=sel.astype(bool)
        mass=err[1][active].sum()
        if not mass:return None
        def delta(a):
            z=err[a]-err[3]
            return ci24((z*active).sum(1)[active.any(1)]/(mass/active.any(1).sum()))
        return dict(pairs=int(active.any(1).sum()),count=int(active.sum()),relative=float(np.sqrt(mass/ref[active].sum())),
            recovery=[float(1-e[active].sum()/mass)for e in err],overWrong=delta(4),overRandom=delta(5),overMid=delta(1))
    all0=np.ones_like(ok,dtype=bool)
    return {k:group(t0)for k,t0 in dict(all=all0,correct=ok,equal=match,clean=noover,congeneric=same,other=~same,latin=all0&[1,0],alias=all0&[0,1]).items()}
def main():
    check_write(Z,1<<28)
    d=done('probe1');r=np.load(d/'probe.npz');ids=r['ids'];n=len(ids)
    assert read(d/'probe.json')['lock']==sha(Z/'locked.json')
    pred=np.load(Z/'forecast.npz')
    rows=read(Z/'design.json')['rows']
    names=[[set(rows[16*i+j]['ids'][9:-7])for j in range(4)]for i in ids]
    clean=np.repeat([[not ((a|b)&(c|d))]for a,b,c,d in names],2,1)
    length=np.array([[len(rows[16*i+j]['ids'])-16 for j in range(4)]for i in ids])
    match=length[:,::2]==length[:,1::2]
    v=panel()
    same=np.repeat([[v[i]['same']]for i in ids],2,1)
    gold=np.array([v[i]['gold']for i in ids])
    ok=(r['y'][...,:11].argmax(-1)==gold[:,None,None])
    valid0=ok.reshape(n,4,2,2).all(-1)
    report=dict(hit=ok.sum((0,2)).tolist(),valid=valid0.sum((0,2)).tolist(),both=int(ok.all((1,2)).sum()),causal={},forecast={})
    store0=dict(ids=ids,valid=valid0,match=match,clean=clean)
    grads=r['grad'];probes=r['dgrad'];y=r['causal'].astype(float)
    mar=y[:,:,:,1]-np.take_along_axis(y,gold[None,:,None,None],axis=-1)[...,0]
    report['causal']['margin']=causal(mar[...,None],valid0[:,0],match,clean,same)
    for reg,sl in [('prefix',slice(0,9)),('query',slice(9,15))]:
        dd=vectors(grads[:,:,:,sl])
        q=vectors(probes[:,:,:,sl])
        report['causal'][reg]=causal(q,valid0[:,0],match,clean,same)
        u=contrast(dd)
        b=pred['basis'][:,sl].reshape(96,-1)
        err={'zero':mag(u)}
        for k in pred.files:
            if k=='basis':continue
            p=(pred[k].astype(np.float32)@b).reshape(u.shape)
            err[k]=mag(u-p)
        for k,val in err.items():store0[reg+'_'+k]=val
        def calc(mask):
            den=err['zero'][mask].sum()
            if not den:return None
            z=mask.any((1,2))
            def avg(x):return ci24((x*mask).sum((1,2))[z]/(den/z.sum()))
            return dict(n=int(mask.sum()),gain={k:float(1-val[mask].sum()/den)for k,val in err.items()},
                        over={k:avg(val-err['hs14'])for k,val in err.items()if k in ('zero','hs0','form','length')})
        all0=np.ones_like(valid0)
        tab={k:calc(sel)for k,sel in dict(all=all0,correct=valid0,equal=all0&match[:,None],different=all0&~same[:,None],clean=all0&clean[:,None]).items()}
        for j in range(4):tab['q'+str(j+15)]=calc(all0&(np.arange(4)==j)[None,:,None])
        energy=mag(dd);rho=np.einsum('...i,...i->...',dd[:,:,::2],dd[:,:,1::2])/np.sqrt(energy[:,:,::2]*energy[:,:,1::2])
        alias=(u[:,:,0]*u[:,:,1]).sum(-1)/np.sqrt(err['zero'][:,:,0]*err['zero'][:,:,1])
        tab['cos']=ci24(rho);tab['aliasCos']=ci24(alias);tab['cleanAliasCos']=ci24(alias[clean[:,0]])
        def gap(i,j):
            return float(1-mag(u[:,i]-u[:,j]).sum()/mag(u[:,i]).sum())
        tab['retain']=[gap(0,1),gap(0,2),gap(0,3)]
        report['forecast'][reg]=tab
        print(reg,tab['all'],report['causal'][reg]['all'])
    np.savez(Z/'errors.npz',**store0)
    write(Z/'scores.json',report)
if __name__=='__main__':main()
