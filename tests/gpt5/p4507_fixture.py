"""CPU fixtures only. Never part of research sample counts."""
from types import SimpleNamespace
import torch as t
import p4507_mediation as md
import p4507_capture as cp
def readtest():
    # Independent slow attention sum on a tiny, fully isolated CPU tensor.
    t.manual_seed(4507)
    d=16
    lin=lambda n:t.nn.Linear(d,n,bias=False)
    att=SimpleNamespace(scaling=128**-.5,q_proj=lin(5120),k_proj=lin(1024),v_proj=lin(1024),
                        q_norm=t.nn.Identity(),k_norm=t.nn.Identity())
    layer=SimpleNamespace(self_attn=att,input_layernorm=t.nn.Identity())
    net=SimpleNamespace(G=5,rotate=lambda q,k:(q,k))
    m=t.ones(8,1,64,64,dtype=t.bool).tril()
    m[:,:,:,:15]=False
    x=t.randn(8,64,d);x[4:,:53]=x[:4,:53]
    select=t.zeros(8,64,dtype=t.bool);select[:,49:53]=True
    vals=dict(zip(cp.SITES,cp.features(t,net,layer,x,(),m,select,54)))
    for k in ('vN','name','kN'):assert t.equal(vals[k][:4],vals[k][4:])
    for b in (2,6):
        for h in (0,5,8,39):
            for j,w in [(54,'PN'),(63,'EN'),(63,'EP')]:
                g=h//5
                q=att.q_proj(x[b,j]).view(40,128)[h]
                k=att.k_proj(x[b]).reshape(64,8,128)[:,g]
                v=att.v_proj(x[b]).reshape(64,8,128)[:,g]
                score=(k@q)*att.scaling
                prob=t.softmax(score.masked_fill(~m[b,0,j],-t.inf),0)
                a=slice(49,53) if w.endswith('N') else slice(54,55)
                assert t.allclose(vals['mass'+w][b,h],prob[a].sum(),atol=1e-6)
                assert t.allclose(vals['read'+w][b].view(40,128)[h],prob[a]@v[a],atol=1e-6)
def regression():
    import numpy as np
    import p4507_predict as pr,p4507_identity as ident
    q={'cases':[dict(family=str((j//8)%44)) for j in range(376+1360)]}
    rng=np.random.default_rng(4507);x=rng.standard_normal((1360,12))
    W=pr.solve(q,x@x.T)
    fam=np.tile(pr.fam(q).repeat(8),2)
    assert np.max(abs(W[fam[:,None]==fam[None,:680]]))==0
    assert np.max(abs(W[(np.arange(1360)[:,None]&4)!=(np.arange(680)[None,:]&4)]))==0
    # Alter all held-out rows in one family: all weights for other held-out
    # rows of this same family must be unchanged.
    y=x.copy();y[0]*=-2
    a=np.where(fam==fam[0])[0];a=a[(a!=0)&(a!=2)]
    assert np.allclose(pr.solve(q,y@y.T)[a],W[a],atol=1.e-12)
    z=np.repeat(np.eye(170),2,axis=0)
    assert ident.compare(z@z.T)[0].sum()==340
    assert ident.compare(np.zeros((340,340)))[0].sum()==170
    assert ident.compare(z[np.arange(340)^np.tile([0,2,0,2],85)]@z[np.arange(340)^np.tile([0,2,0,2],85)].T)[0].sum()==0
def test():
    t.manual_seed(4507)
    t.set_num_threads(2)
    for dtype in (t.float32,t.bfloat16):
        # Test each block separately: a head with the same index at another
        # layer must not be changed accidentally.
        for l,first,bits in [(28,6,[1,2]),(30,5,[4,8])]:
            peer=t.randn(4,5120,dtype=t.bfloat16)
            out=t.randn(4,32,5120,dtype=dtype)
            want=out.clone()
            for a in range(32):
                roles=[0,5,10,15]+[0,5]*6
                for j,b in enumerate(bits):
                    if roles[a%16]&b:
                        s=slice((first+j)*128,(first+1+j)*128)
                        want[:,a,s]=peer[:,s]
            md.pin(t,out,l,peer)
            assert t.equal(out,want)
        width=10009;ml=SimpleNamespace(down_proj=t.nn.Linear(width,12,bias=False,dtype=dtype))
        x=t.randn(3,32,12,dtype=dtype);z=t.randn(3,32,width,dtype=dtype)
        for j in range(4,16):
            for s in [0,16]:
                x[:,s+j]=x[:,s+(j%2)];z[:,s+j]=z[:,s+(j%2)]
        z0=z.clone();ref=ml.down_proj(z0)
        M,before,after,energy=md.transplant(t,ml,x,z)
        assert t.isfinite(energy).all() and t.equal(before,z0[:,:,9998]) and t.equal(after,z[:,:,9998])
        for s in [0,16]:
            for d in [0,1]:
                a=s+d;b=s+1-d
                assert t.equal(M[:,a],ref[:,a]) and t.equal(M[:,a+12],ref[:,b])
                copy=z0[:,a].clone();copy[:,9998]=z0[:,b,9998]
                assert t.equal(z[:,a+4],copy) and t.equal(M[:,a+4],M[:,b+10])
                assert t.equal(z[:,a+10],z[:,b+4])
                assert t.equal(z[:,a+6],z0[:,a]) and t.equal(z[:,a+8],z0[:,a])
        z=z0.clone();z[0,7,0]=100
        try:md.transplant(t,ml,x,z)
        except (RuntimeError,ValueError,AssertionError) as exc:
            assert 'pre-treatment' in str(exc)
        else:raise AssertionError('untreated unequal arms accepted')
if __name__=='__main__':
    with t.inference_mode():test();readtest();regression()
    print('isolated CPU checks: 32 arms, intervention boundaries, attention reads, held-out family and strict identity controls passed')
