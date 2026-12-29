"""Blind transfer. No held-out intervention outcomes or catalogue labels."""
from p4719b_panel import *
from p4717_predict import fit,lock,t,response
methods=['names','embed','h8','h14','noReceiver','swap']
def mapping(x,pos,doc):
    rows=doc['donors'][::2];n=len(rows)
    idx=t.arange(n*2,device=x.device);p=pos[:n*2]
    f=t.stack([x[i*2,r['start']:r['start']+len(r['name'])].mean(0)for i,r in enumerate(rows)])
    b=x[idx[::2],p[::2]-9]
    z=x[idx,p]-x[idx^1,p]
    v=x[idx,p-1]-x[idx^1,p-1]
    # first 24 rows after aliases are the reference donors from P4717
    a=x[n*2:n*2+24];q=pos[n*2:n*2+24]
    j=t.arange(24,device=x.device)
    hist=t.stack([a[j,q-1],a[j,q]],1)
    old=t.cat([t.stack([a[j[::2],q[::2]-13],a[j[::2],q[::2]-8]],1),hist[::2]-hist[1::2]],1)
    test=t.stack([f,b,v[::2],z[::2]],1)
    def center(h,g):
        u=h.double().reshape(g,-1,4,h.shape[-1])
        return t.nn.functional.normalize(u-u.mean(1,keepdim=True),dim=-1,eps=1.e-8).flatten(0,1)
    old=center(old,3);test=center(test,2)
    # constant rose has no between-object word signal
    m=t.einsum('npd,kpd->pnk',t.cat([old,test]),old).cpu().numpy()
    return np.stack([m[0],m[[0,2,3]].mean(0)])
def predict(path,tag,F,keyout="forecast"):
    source=p17/'cross'/tag[0]/'frame0.npz'
    oldF=p18/'cross'/tag[0]/'forecast.npz'
    with np.load(source)as a:
        y=(response(a['V'])-response(a['common'])[:,:,:,None]).reshape(N,2,12,11)
    recv=dict(np.load(oldF));zs=[];weights=[]
    for key in methods:
        m=dict(names='embed',noReceiver='h14',swap='h14').get(key,key)
        i=int(key!='names')
        k=F[m][i];w=k[12:]@np.linalg.inv(k[:12]+np.eye(12)*.25)
        if key=='swap':w=w[np.arange(len(w))^1]
        h=fit(recv[m+'0'][0,i],y)
        if key=='noReceiver':h=np.broadcast_to(h.mean(0),h.shape)
        h=h-h.mean(2,keepdims=True)
        zs.append(np.einsum('ij,nrjc->nric',w,h));weights.append(w)
    write(path/'source.json',dict(methods=methods,train=sha(source),receiverKernel=sha(oldF)))
    lock(path,keyout,dict(**F,pred=np.stack(zs),weights=np.stack(weights)),[path/'plan.json',path/'source.json'])
