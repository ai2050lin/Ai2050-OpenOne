"""Bidirectional wrong-owner and wrong-position controls for cross-register path transfer."""
from p4558_base import *
ARMS=['native','same','peer','alias','wrong','cross','rival','shift']
def build(t,U,V,W,ii):
    delta=V-U
    def size(x):
        h=x.transpose(1,2).reshape(8,7,-1)
        return t.nn.functional.linear(h,W).norm(dim=-1)
    norm=size(delta)
    m=t.minimum(norm,norm[ii^4]);goal=t.minimum(m,m[ii^2])
    def scale(x,n,den):return x*(n/den.clamp_min(1.e-20))[:,None,:,None]
    matched=scale(delta,goal,norm)
    # This last rotation is an orientation check. Its isolated vector has the same norm, even when rescaled up.
    shifted=scale(delta.roll(1,2),goal,norm.roll(1,1))
    achieved=size(matched);alt=size(shifted)
    stats=t.stack([norm,goal,achieved,alt],-1)
    z=t.stack([t.zeros_like(delta),matched,matched[ii^4],matched[ii^1],matched[ii^5],matched[ii^3],matched[ii^7],shifted[ii^1]],1)
    return U[:,None]+z,stats
def run(p,d):
    pairs=read(D/'materials/local/pairs.json')
    rows=frames();ids=np.array([e['ids']for e in pairs])
    take=(ids[:,:,None]*4+np.arange(4)).reshape(-1,8)
    t,old,log=entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        blocks,m,rot=init58(t,net,old,rows,ii)
        stream=[]
        for ix in t.tensor(take,device='cuda'):
            k=t.tensor([rows[h]['pos']for h in take[len(stream)]],device='cuda')
            require(t.equal(k,k[ii^4])and t.equal(k,k[ii^2]),'matched lengths')
            src=source(t,k);angle=packpos(t,rot,src[0],ii)
            stream.append([ix,src,angle,None])
        n=len(rows)
        buffer=t.empty((2,n,40,64,128),dtype=t.bfloat16,device='cuda')
        targets=t.empty((2,n,40,7,128),dtype=t.float32,device='cuda')
        tail=t.empty((2,n,7,5120),dtype=t.bfloat16,device='cuda')
        record=t.empty((16,len(stream),8,7,4),device='cuda')
        replay=t.zeros((40,len(stream)),device='cuda',dtype=t.int32)
        active=(ii>0)[None,:,None,None,None]
        log('prepared',1,41)
        for l in range(40):
            with net.block(l)as layer:
                for j,r in enumerate(blocks):
                    if l<8:
                        early(t,net,old,layer,r,rot,m,ii,l)
                        if l==7:r[0].pop(1)
                        continue
                    h=r[0];w=r[1].shape[1]
                    if l<20:
                        r[0]=[old.apply(layer,pad(t,v),m,rot)[:,:w].contiguous()for v in h]
                        continue
                    src=r[8];part=slice(8*j,8*j+8)
                    for ix in range(2):
                        x=pad(t,h[ix]);y,k,v,_,u,_=readname(t,layer,net,x,m,rot,src,ii)
                        if ix==0:
                            buffer[0,part]=k;buffer[1,part]=v
                            if l==20:tail[0,part]=x[ii[:,None],src[0]]
                            tail[1,part]=y[ii[:,None],src[0]]
                        targets[ix,part]=u
                        h[ix]=y[:,:w].contiguous()
                if l>=20:
                    W=layer.self_attn.o_proj.weight.float()
                    for j,row in enumerate(stream):
                        ix,src,angle,state=row
                        if state is None:state=tail[0,ix][:,None].expand(-1,8,-1,-1)
                        target=None
                        if l<36:
                            values,record[l-20,j]=build(t,targets[0,ix],targets[1,ix],W,ii)
                            target=(values,active)
                        row[3]=propagate(t,net,layer,state,(buffer[0,ix],buffer[1,ix]),angle,src,ii,target)
                        replay[l,j]=(row[3][:,0]!=tail[1,ix]).sum()
                log('B'+str(l),l+1,41);require(not replay[l].any().item(),'native suffix')
        del buffer,targets
        y=t.cat([r[3][:,:,-1]for r in stream])
        s=p56.score56(t,net,y,log).reshape(-1,2,2,2,8,15)
        end=t.cat([t.stack([x[ii,r[2][:,-1]]for x in r[0]],1)for r in blocks])
        checks=p56.score56(t,net,end,log).reshape(-1,2,2,2,15)
        metrics=record.cpu().numpy()
        log('saving',41,41);np.savez(d/'field.npz',score=s,take=take,dose=metrics,replay=replay.cpu().numpy(),reference=checks)
        ref=field('joint')['score']
        require(np.array_equal(checks,ref[...,[1,9],:]),'C R replay')
        require(np.array_equal(s[...,0,:],checks[ids,...,0,:]),'pair replay')
        require(np.isfinite(metrics).all()and np.isfinite(s).all()and np.allclose(metrics[...,1:2],metrics[...,2:],atol=1.e-6,rtol=2.e-5),'dose')
if __name__=='__main__':
    spec=dict(SPEC,cuda=True,arms=ARMS,scope2="All 396 within-genus equal-token pairs selected without behavioral access; primary same gold both panels + subset no trigram/token overlap. Supplement same is small (18 pairs). C/R exact replay. Budget 64MiB and 3600s.",
        method="In B20..35 replace only C name contribution to 7 suffix slots by native C write plus scaled donor (R-C) write. At each block, position, register, match FP32 post-O norms down to minimum of both plants and both prefixes. Donor assignments same form correct vs wrong plant, other form correct vs wrong, other form other prefix correct vs wrong. Last arm other form from correct plant rotated one suffix position, rematched to same norm. No cue labels or lookup inside model. No weight edit.",
        decision="Contrast errors vs R and F relative to C with interventions in both plants. Alias evidence requires lower bounds >0 vs wrong owner, positive G vs C, both forms, compare wrong position. Report unweighted where <4 families and not as replication. Same-register positive control required. Sensitivity with cross-prefix donor and no overlap. No persistent edit.")
    gpu(protocol('donors',spec,['donors'],['materials','joint']),run)
