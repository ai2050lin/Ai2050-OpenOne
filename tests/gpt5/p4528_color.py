"""Separate the output-token contrast subspace of the actual flower palette from the rest.
These are external scoring arithmetic tests. The language model is never modified."""
import p4524_base
from p4528_base import *
def basis28(q):
    from safetensors import safe_open
    root=grid.parent.MDL;sh=q['snapshot']['hashes'];f='model.safetensors.index.json'
    need(file_sha(root/f)==sh[f],'model index')
    index=read(root/f)['weight_map'];fn=index['lm_head.weight']
    need(fn==index['model.norm.weight'] and file_sha(root/fn)==sh[fn],'output')
    choices=q['design']['choices'];ids=sum(choices,[])
    with safe_open(root/fn,framework='pt',device='cpu')as s:
        w=s.get_tensor('lm_head.weight')[ids].double().numpy()
        gain=s.get_tensor('model.norm.weight').double().numpy()
    Z=(w[1:]-w[:1])*gain
    U,z,T=np.linalg.svd(Z,full_matrices=False)
    need(z[-1]>1.e-9*z[0] and np.max(abs((Z@T.T)@T-Z))<1.e-10,'span')
    shapes=[T.T]
    for seed in (452801,452802,452803):
        A=np.random.default_rng(seed).normal(size=T.T.shape)
        shapes.append(np.linalg.qr(A,mode='reduced')[0])
    return np.stack(shapes),Z,ids
def direct28(q,log):
    spaces,Z,ids=basis28(q)
    m,t,corr,get=bank27(q);n=len(corr)
    H=unit23(state27(bundle27('fresh'),40,3).reshape(-1,5120))
    check=float(abs(((H@spaces[0])@spaces[0].T-H)@Z.T).max())
    need(check<1e-10,'native terminal span')
    log('output span',1,10)
    f=panel28(F28);N=f['norms'];R=f['rms'];C=f['centered']
    orig=C.sum(0);alt=C[0].copy();scaled=[]
    A=panel28(AUX23)
    # Score projection at original unit length; do not renormalize the complementary subspace.
    t0=coeff28()[8:];data=dict(bases=spaces,directions=Z)
    guard={};proj=[];rows=[];summary=[];details={}
    for k,(key,l,p)in enumerate(SITES27):
        x=unit23(get(l,p));mu=unit23(state27(t,l,p)).mean(0);xb=x-mu
        p0=np.stack([xb@Q for Q in spaces])
        proj.append(p0)
        fac=np.stack([(R[k,0,o]*R[k,1,1-o])/(N[k,:,0,o,None]*N[k,None,:,1,1-o])for o in (0,1)])
        scaled.append(fac);alt+=C[k+1]*fac
        if key in ('name12','answer34'):
            weights=A[key+'_W'];raw=x[:895].reshape(-1,5120)
            value=(weights@raw.T).reshape(64,895,2,2)
            feats=[((weights@Q)@(raw@Q).T).reshape(value.shape)for Q in spaces]
            guard[key]=(value,np.stack(feats))
        for h,Q in enumerate(spaces):
            rows.append(dict(site=key,projection=h,energyFraction=float(np.sum(p0[h]**2)/np.sum(xb**2))))
        log(key,k+2,10)
    n0,n1=guard['name12'];a0,a1=guard['answer34']
    expected=abs(n0*a0).max((2,3))
    need(abs(expected-panel28(W27)['truth']).max()<1e-10,'original alerts')
    truth=expected>.1
    flags={name:unique28(v)for name,v in [('reference',orig),('candidate',alt)]}
    for k in flags:need(np.array_equal(flags[k],(panel28(N28)['full_'+k]==1).all((0,2))),'match original')
    D=panel28(D28);idx=np.arange(895);lost=D['A_lost'];kept=D['A_base']&~lost
    for h,tag in enumerate(['color','random1','random2','random3']):
        remove=np.zeros_like(orig);removeAlt=np.zeros_like(orig)
        for k,P in enumerate(proj):
            for o in (0,1):
                piece=t0[k]*(P[h,:,0,o]@P[h,:,1,1-o].T)
                remove[o]+=piece;removeAlt[o]+=piece*scaled[k][o]
        after=abs((n0-n1[h])*(a0-a1[h])).max((2,3))
        data[tag+'_guard']=after
        other=after>.1
        details[tag]=dict(positives=int(other.sum()),removed=int((truth&~other).sum()),added=int((other&~truth).sum()),
             meanChange=float(abs(after-expected).mean()),maxChange=float(abs(after-expected).max()))
        for name,base,part in [('reference',orig,remove),('candidate',alt,removeAlt)]:
            afterRank=ranks28(base-part);winner=(afterRank==1).all((0,2))
            b=flags[name];data[tag+'_'+name]=afterRank
            summary.append(dict(space=tag,method=name,n=n,original=int(b.sum()),remain=int((b&winner).sum()),drop=int((b&~winner).sum()),
                add=int((~b&winner).sum()),joint=int((winner&corr).sum()),kept54=int(winner[idx[kept]].sum()),lost20=int(winner[idx[lost]].sum()),
                rmsFraction=float(np.std(part)/np.std(base)),maxAbs=float(abs(part).max())))
        log(tag,7+h,10)
    archive20(C28,**data)
    return dict(ids=ids,dimensions=len(Z),reconstruction=check,guard=details,limit='Only differences between the selected first-token rows, multiplied by native final RMS gain. The final norm scale is common to all logits for one vector. Removal at earlier sites for the external score keeps original magnitudes fixed. No removal inside the actual model. Other codes for the color may exist. Three controls descriptive.'),rows,summary
if __name__=='__main__':
    stage28(C28,direct28,SPEC28['color'],[F28,D28,N28])
