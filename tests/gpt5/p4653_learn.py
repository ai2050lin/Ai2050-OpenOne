"""Two gradient steps followed by virtual global parameter updates."""
from p4653_screen import *
def arr(x):return x.detach().cpu().numpy()
def tensors(rr):
    x,last=old.inputs([r['ids'] for r in rr])
    im=t.tensor([r['ids']+[-2]*(s.W-len(r['ids']))for r in rr],device=C)
    return x,last,im
def tokens(rows):
    ids=[list(dict.fromkeys(r['ids'][r['start']:r['end']])) for r in rows]
    k=max(map(len,ids))
    return t.tensor([r+[-1]*(k-len(r))for r in ids],device=C)
def mapping(im,tok,r):
    return (im[:,:,None]==tok.repeat_interleave(r,0)[:,None,:]).float()
def score(y):return y[...,1]-np.max(np.delete(y,1,-1),-1)
def choose(y):
    lead=score(y)
    return np.where((lead>=.25).any(0),(lead>=.25).argmax(0),lead.argmax(0))
def scale(m,h):
    a,u,d=m
    if np.isscalar(h):return (a*float(h),u,d*float(h))
    k=t.as_tensor(h,dtype=t.float32,device=C)
    return (mul(a,k),u,mul(d,k))
@t.no_grad()
def evaluate(x,last,mp,models,r,lo,hi):
    n=len(x)//r
    batch=max(1,3000//len(x))
    ys=[]
    for start in range(0,len(models),batch):
        group=models[start:start+batch]
        y=t.empty(len(group)*len(x),s.W,s.H,device=C)
        with s.layers(0)as (l,):
            for j,(e,u,d)in enumerate(group):
                for i in range(0,len(x),48):
                    h=slice(i,min(i+48,len(x)))
                    ix=t.arange(h.start,h.stop,device=C)//r
                    z=block0(l,x[h]+mp[h]@e[ix],u[ix],d[ix])
                    off=j*len(x)+i
                    y[off:off+len(z)]=z
        for k in range(1,40):
            s.fwd(y,k,48)
            if k%6==1 or k==39:s.log('eval %d/%d B%d'%(start+len(group),len(models),k),int(lo+(hi-lo)*(start+len(group)*(k+1)/40)/len(models)))
        ys.append(arr(s.score(y,last.repeat(len(group))).reshape(len(group),n,r,11)))
        del y
    val=np.concatenate(ys);assert np.isfinite(val).all()
    return val
def job():
    panel=init();qual=read(Z/'qualification.json')
    test=s.out.name.endswith('3')
    if test:
        lock=read(Z/'prediction.json')
        for name,h in lock.items():assert sha(Z/name)==h
        write(s.out/'lock.json',dict(pred=sha(Z/'prediction.json')))
    ii=[o['a']for o in qual['dirs']]if test else [o['index']for o in qual['items']if not o['heldout']and o['gold']!=1]
    rr=[panel[6*i]for i in ii];x,last,im=tensors(rr)
    tok=tokens(rr);n=len(rr);k=tok.shape[1]
    tgt=t.ones(n,dtype=t.long,device=C)
    mp=mapping(im,tok,1);mask=s.span(rr)
    with s.layers(0)as (l,):
        sizes=[m.out_features for m in triple(l)]
    model=(t.zeros(n,k,s.H,device=C),t.zeros(n,1,s.H,device=C),t.zeros(n,1,sum(sizes),device=C))
    deltas=[];labels={};errors=[]
    for j in range(2):
        y,err,(z,u,d)=bg((x,last,mask,mp,tgt),t.arange(n,device=C),model,j*32,32*(j+1))
        errors.append(err)
        def take(key,v):labels[key+str(j)]=arr(v)
        E=z.sum(1);ge=norm(E);gw=gram(u,d)
        assert (ge>0).all() and (gw>0).all()
        take('y',y);take('g',E.sum(1));take('gn',ge);take('wn',gw)
        for key,v in zip('qkv',d.split(sizes,-1)):take(key,s.pool(v,mask))
        a=mul(unit(E),(3/ge).clamp_max(.08));b=mul(d,(3/gw).clamp_max(.4)/gw)
        model=a,u,b
        deltas.append(model)
    y0=np.load(Z/(s.tag[0]+'1')/'y.npy')[np.array(ii)*6]
    err=abs(y0-labels['y0']).max()
    assert err<.002,err
    m=(deltas[0][0]+a,catdim(deltas,1),catdim(deltas,2))
    np.savez(s.out/'learn.npz',ii=ii,ids=arr(tok),e=arr(m[0]),u=arr(m[1]),d=arr(m[2]),err=errors,base=err,**labels)
    first=deltas[0]
    del x,mp,deltas,z
    doses=np.array([.25,.5,1,2,4,8],dtype='f')
    # Calibrate exclusively on the original English question.
    en=[panel[6*i]for i in ii]
    x,last,im=tensors(en)
    y=evaluate(x,last,mapping(im,tok,1),[scale(m,h)for h in doses]+[first],1,64,76)[:,:,0]
    err=abs(y[-1]-labels['y1']).max();assert err<.002,err
    pick=choose(y[:-1])
    np.savez(s.out/'cal.npz',train=y[:-1],pick=pick,doses=doses,err=err)
    s.log('lock '+sha(s.out/'cal.npz'),76)
    if test:
        batches=[[panel[6*o[key]+j]for key in 'abc'for j in range(6)]for o in qual['dirs']]
    else:batches=[[panel[6*i+j]for j in [0,2]]for i in ii]
    r=len(batches[0])
    x,last,im=tensors(sum(batches,[]))
    outcomes=evaluate(x,last,mapping(im,tok,r),[scale(m,h)for h in doses],r,76,99)
    err=abs(outcomes[:,:,0]-y[:-1]).max()
    np.savez(s.out/'effects.npz',y=outcomes,err=err,lock=sha(s.out/'cal.npz'))
    assert err<.002,err
def catdim(delta,k):return t.cat([m[k] for m in delta],dim=1)
if __name__=='__main__':runjob(job)
