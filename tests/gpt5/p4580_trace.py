"""B26 V formation. Changes on two residual streams, signed projected contributions."""
from p4580_base import *
from p4574_forecast import rowtable
rid,pos=np.nonzero(mask)
first=pos==0
last=pos==length[rid]-1
select=[np.ones_like(first),first,~(first|last),last]
def pair(v):return v[:,0]-v[:,1]
def dot(a,v):
    return np.einsum('ngd,ngd->ng',a.reshape(-1,8,128),v.reshape(-1,8,128),dtype='f8')
def norm(x):return dot(x,x)
def pooled(x):
    return np.stack([x[s].sum(0)for s in select])
def embed():
    seq=[t for x in plants for s in x['token'] for _ in range(2)for t in s]
    ids=np.asarray(seq)
    e=rowtable('model.embed_tokens.weight',seq)
    return ids,np.stack([e[i]for i in seq]).astype('f4')
def W26():
    g=rowtable('model.layers.26.input_layernorm.weight',None)
    return (rowtable('model.layers.26.self_attn.v_proj.weight',None)*g).astype('f4')
def test_proj(f,st,x,W):
    r=take('x'+str(st),f)
    u=x.reshape(-1,5120)
    d=np.sqrt((u*u).mean(-1)+1e-6)
    p=u@W.T
    err=np.linalg.norm(r[:,:,:-1].reshape(-1,1024)-p)/np.linalg.norm(p)
    need(np.allclose(d,r[:,:,-1].reshape(-1),rtol=2e-6) and err<1e-5,'projection')
    return float(err)
def projection(f):
    v=take('V',f).reshape(len(rid),2,-1)
    dv=pair(v)
    need(not dv[first].any(),'first')
    den=pooled(norm(dv))
    end=take('x52',f)[:,:,-1:]
    perStage=[];perRole=[];diff=[];terminal=[]
    prevA=prevB=0.
    for st in range(53):
        z=take(f'x{st}',f)
        need(np.isfinite(z).all() and z.shape==(len(rid),2,1025)and not pair(z[first]).any(),'shape')
        a=z[:,:,:-1]/z[:,:,-1:]
        b=z[:,:,:-1]/end
        va=pair(a);vb=pair(b)
        # Axes [role, group, metric]. Raw numerators preserve signs even for near-zero early effects.
        raw=np.stack([pooled(dot(va-prevA,dv)),pooled(dot(vb-prevB,dv)),
             pooled(norm(va-dv)),pooled(norm(a[:,0]-v[:,0])),pooled(dot(a[:,0],v[:,0]))],-1)
        perStage.append(raw)
        prevA=va;prevB=vb
        if st in [0,16,40,52]:
            terminal.append(np.stack([dot(va,dv).sum(1),norm(va-dv).sum(1)],1))
            diff.append(dot(va,dv).sum(1))
        if st%10==0:print(clock(),f,st,'/52',flush=True)
    raw=np.stack(perStage)
    native=pooled(norm(v[:,0]))
    def parts(x):return np.stack([x[0],*[x[1+2*i+j:1+2*k:2].sum(0) for i,k in [(0,8),(8,20),(20,26)] for j in (0,1)]])
    led=parts(raw[...,:2])
    # Paired family uncertainty for the cumulative signed fraction, retaining two forms and both foci.
    per=np.stack([np.bincount(rid//4,weights=t) for t in [*diff,norm(dv).sum(1)]],1)
    cis={}
    for s,sel in splits.items():
        z=boot(per,sel)
        cis[s]=ci(z[:,:4]/z[:,4:])
    role=led.sum(2)/den.sum(1)[None,:,None].clip(min=1.e-12)
    gqa=led[:,0]/den[0][None,:,None]
    err=(raw[:,0,:,2:4].sum(1)/np.array([den[0].sum(),native[0].sum()]))
    need(err[-1,0]<.01 and err[-1,1]<.001,'V residual')
    summary=dict(den=den.tolist(),energy=den.sum(1).tolist(),native=native.tolist(),ledger=role.tolist(),gqa=gqa.tolist(),relativeError=err.tolist(),cumulative=cis)
    save80(f'trace{f}.json',summary)
    np.savez(B/f'ledger{f}.npz',raw=raw,per=per,tokens=np.stack(terminal),total=norm(dv))
    print('role,group',den.sum(-1)/den.sum(-1)[0],den[0]/den[0].sum())
    print('contributions',role[:,0].T,'err',err[[0,16,40,52]])
if __name__=='__main__':projection(int(sys.argv[-1]))
