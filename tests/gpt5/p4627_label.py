from p4627_cause import *
from p4627_atlas import ci
def select(d):
    rr=mainrows(d);out=[]
    for i,r in enumerate(rr):
        pair=d['pairs'][r['pair']]
        a,b=pair['objects'];k=r['k']
        if (pair['panel'],k)in [('order',2),('two',0)]and a['truth'][k]!=b['truth'][k]:out.append(i)
    assert len(out)==42*8
    return out
def evaluate(d,ix,y):
    rr=mainrows(d)
    out={}
    for name,k in [('flower',0),('order',2)]:
        ids=[i for i,j in enumerate(ix) if rr[j]['k']==k]
        a=y[:,ids,:11] if k==0 else y[:,ids,11:]
        a=a.reshape(8,-1,2,2,2,a.shape[-1]).astype(float)
        truth=np.array([rr[ix[j]]['truth']for j in ids]).reshape(-1,2,2,2)
        assert np.all(truth[...,0]!=truth[...,1])
        def take(t0):return np.take_along_axis(a,np.broadcast_to(t0,a.shape[:-1])[...,None],axis=-1)[...,0]
        z=(take(truth)-take(truth[...,::-1])).mean(-1)
        acc=(a.argmax(-1)==truth).mean(-1)
        swap=(a.argmax(-1)==truth[...,::-1]).mean(-1)
        v=a[...,0,:]-a[...,1,:];v-=v.mean(-1,keepdims=True)
        ratio=np.sqrt(((v-v[:1])**2).mean((1,2,3,4))/(v[0]**2).mean())
        pair=z.mean((2,3))
        out[name]=dict(n=len(truth),signed=[ci(val) for val in pair],rms=ratio.tolist(),wins=[ci(val.mean((1,2))) for val in acc-swap],acc=acc.mean((1,2,3)).tolist(),postpre=z.mean((1,2)).tolist(),r_more=ci(pair[3]-pair[4]),r_loss=ci(pair[0]-pair[4]),ew_loss=ci(pair[0]-pair[3]))
    return out
@t.no_grad()
def run(d):
    rr=mainrows(d);ix=select(d)
    x,last=engine.inputs([rr[i]['ids']for i in ix]+[[0]*28])
    x=x[:-1];last=last[:-1]
    for i in range(8):
        s.fwd(x,i,40);s.log('early '+str(i),i+1)
    mask=(t.arange(s.W,device=x.device)[None,:]>last[:,None]-6)&(t.arange(s.W,device=x.device)[None,:]<=last[:,None])
    u=remove(x,mask);x=t.stack([x,u,x,u]);del u
    for i in range(8,14):
        with s.layers(i)as ls:
            l=ls[0]
            for j in range(0,len(last),32):
                m=slice(j,j+32)
                for b in range(4):
                    v=x[b,m]
                    if b<2:v.copy_(s.block(l,v));continue
                    w=l.self_attn(l.input_layernorm(v),position_embeddings=s.rot,attention_mask=None)[0]
                    v.add_(remove(w,mask[m]))
                    v.add_(remove(l.mlp(l.post_attention_layernorm(v)),mask[m]))
        s.log('write '+str(i),10+2*(i-8))
    x=t.cat([x,x])
    for i in range(14,40):
        with s.layers(i)as ls:
            for j in range(0,len(last),40):
                m=slice(j,j+40)
                for b in range(8):
                    v=x[b,m]
                    v.copy_(s.block(ls[0],v) if b<4 else intervene(ls[0],v,last[m],t.ones_like(last[m],dtype=t.bool)))
        s.log('read '+str(i),22+(i-14)*3)
    y=t.stack([s.score(v,last)for v in x]).cpu().numpy()
    err=float(abs(y[0]-np.load(U/'atlas1/scores.npy')[ix]).max())
    assert err<.002 and np.isfinite(y).all()
    np.save(s.out/'y.npy',y)
    write(s.out/'audit.json',dict(err=err,ix=ix,plan=sha(U/'label-plan.md'),results=evaluate(d,ix,y)))
if __name__=='__main__':start27(run)
