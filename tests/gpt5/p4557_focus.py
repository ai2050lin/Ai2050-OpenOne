"""Matched focus order, Q versus K, name and outside keys, mass and conditional allocation."""
from p4557_base import *
from p4555_engine import packpos,propagate
from p4555_survey import source
ARM=['F','A','Q','K','nameK','otherK','mass','conditional']
def compute(t,layer,net,x,m,rot,src,ii):
    q,k,v=net.qkv(layer,x,rot)
    out=masked_output(t,layer,q,k,v,m)
    place,allow,name=src
    Q=q.transpose(1,2)[ii[:,None],place].transpose(1,2).float()
    def logits(h,w):return (h@w.float().transpose(2,3))*layer.self_attn.scaling
    def alloc(y):return y.masked_fill(~allow,-t.inf).softmax(-1)*name
    flip=ii^2
    base=logits(Q,k);alt=logits(Q,k[flip])
    A=alloc(base)
    a=A[flip]
    R=[A,a,alloc(logits(Q[flip],k)),alloc(alt),alloc(t.where(name,alt,base)),alloc(t.where(name,base,alt))]
    t0=A.sum(-1,keepdim=True);t1=a.sum(-1,keepdim=True)
    R.extend([A*(t1/t0.clamp_min(1.e-25)),a*(t0/t1.clamp_min(1.e-25))])
    values=t.stack([w@v.float()for w in R],1)
    dev=(values-values[:,:1]).square().sum((2,3,4))
    mass=t.stack([w.sum(-1)for w in R],1)
    change=(mass-mass[:,:1]).square().sum((2,3))
    residual=(R[6]-a+R[7]-A).square().sum((1,2,3))
    return finish(t,layer,x,out),k,v,values,dev,change,residual
def run(p,d):
    t,old,log=entry(d)
    rows=read(SRC56/'frames/local/frame.json')['rows']
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        init,m,rot=packed(t,net,old,rows);blocks=[]
        for x,k,_ in init:
            src=source(t,k);angle=packpos(t,rot,src[0],ii)
            require(t.equal(k,k[ii^2]),'same positions')
            blocks.append([x,src,angle,None])
        del init
        active=(ii>0)[None,:,None,None,None]
        replay=t.zeros((40,len(blocks)),device='cuda',dtype=t.int32)
        dev=t.zeros((16,len(blocks),8,8),device='cuda')
        change=t.zeros_like(dev);interaction=t.zeros_like(dev[...,0])
        log('prepared',1,41)
        for l in range(40):
            with net.block(l)as layer:
                for j,row in enumerate(blocks):
                    small,src,angle,state=row
                    x=pad(t,small);target=None
                    if 20<=l<36:
                        y,K,V,values,dev[l-20,j],change[l-20,j],interaction[l-20,j]=compute(t,layer,net,x,m,rot,src,ii)
                        target=(values,active)
                        if j==0:require(t.equal(y,old.apply(layer,x,m,rot)),'native')
                    else:
                        y=old.apply(layer,x,m,rot)
                        if l>=36:_,K,V=net.qkv(layer,x,rot)
                    if l>=20:
                        if state is None:state=x[ii[:,None],src[0]][:,None].expand(-1,8,-1,-1)
                        row[3]=propagate(t,net,layer,state,(K,V),angle,src,ii,target)
                        replay[l,j]=(row[3][:,0]!=y[ii[:,None],src[0]]).sum()
                    row[0]=y[:,:small.shape[1]].contiguous()
                log('B'+str(l),l+1,41)
                require(not replay[l].any().item(),'native pack')
        E=t.cat([b[3][:,:,-1]for b in blocks])
        score=p56.score56(t,net,E,log).reshape(-1,2,2,8,15)
        values=dict(score=score,dose=dev.cpu().numpy(),mass=change.cpu().numpy(),interaction=interaction.cpu().numpy(),replay=replay.cpu().numpy())
        log('saving',41,41);np.savez(d/'field.npz',**values)
        ref=p56.field('focus')['score']
        require(np.array_equal(score[...,0,:],ref[...,0,:])and np.array_equal(score[...,1,:],ref[...,2,:]),'old and A replay')
        require(all(np.isfinite(v).all()for v in values.values()),'finite')
if __name__=='__main__':
    design=dict(SPEC,cuda=True,arms=ARM,method="Identical P4556 focus rows. B20..35 seven suffix queries, name write only, recipient values always. A=other frame native attention restricted to name. Q only donor queries with all recipient keys. K only all donor keys, nameK swaps only name logits retaining receiver Q; otherK all other logits. Full softmax competition before name write. mass=other name share with own conditional weights; conditional=own share with other name-internal distribution. These matched contrasts are intervention-specific not causal attention attribution by size. Unchanged row and A exact old replay, exclude affected P4556 sham pairs in sensitivity.",
    criteria="Evaluate restoration of A-only effect first, then impact on other frame's output difference and common shift. Paired lower G advantage for Q vs K or reverse and mass vs conditional separately in both panels, both naming forms. Assess whether total attention share can explain A-only changes. Direction and magnitude separate. No hue truth or unique localization from transfer.")
    gpu(protocol('focus',design,['focus'],[]),run)
