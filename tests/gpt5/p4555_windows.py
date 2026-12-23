"""Four non-overlapping read windows, original per-layer donors and equally sized wrong donor."""
from p4555_engine import *
LIMITS=[(0,12),(12,20),(20,28),(28,36)]
def window(p,d):
    t,old,log=entry(d);rec=panel();start=rec['idx'][0];rows=rec['rows'][start*16:]
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        init,mask,rot=packed(t,net,old,rows);chunks=[]
        for x,k,_ in init:
            src=source(t,k);chunks.append([x,src,packpos(t,rot,src[0],ii),[None,None]])
        del init
        dose=t.zeros((40,len(chunks),8,16),device='cuda')
        replay=t.zeros((40,len(chunks),2),dtype=t.int32,device='cuda')
        log('prepared',1,41)
        for l in range(40):
            with net.block(l)as layer:
                for j,row in enumerate(chunks):
                    small,src,angle,states=row;x=pad(t,small);loc=src[0]
                    y,k,v,u,w=natural(t,net,layer,x,mask,rot,src,ii)
                    if l<36:
                        group0=l//20
                        offset=1 if l<12 or 20<=l<28 else 4
                        M=(u+u[ii^1])*.5;c=u-M
                        h=aligned(t,c[ii^2],c.square().sum((1,2,3),keepdim=True))
                        slots=[u]*8;slots[offset:offset+3]=[M,M+h,M-h]
                        a=t.stack(slots,1)
                        active=((ii>=offset)&(ii<offset+3))[None,:,None,None,None]
                        dose[l,j,:,group0*8:group0*8+8]=((a-M[:,None])*active).square().sum((2,3,4))
                    for b in range(2):
                        if l<20*b:continue
                        s=states[b]
                        if s is None:s=x[ii[:,None],loc][:,None].expand(-1,8,-1,-1)
                        target=(a,active) if l<36 and b==group0 else None
                        states[b]=propagate(t,net,layer,s,(k,v),angle,src,ii,target)
                        replay[l,j,b]=(states[b][:,0]!=y[ii[:,None],loc]).sum()
                    row[0]=y[:,:small.shape[1]].contiguous()
                log('B'+str(l),l+1,41)
                require(not replay[l].any().item(),'packing')
        E=t.cat([t.cat([s[:,:,-1]for s in r[3]],1)for r in chunks])
        data=dict(score=score55(t,net,E,log).reshape(-1,2,2,2,2,16,15),dose=dose.cpu().numpy(),replay=replay.cpu().numpy())
        log('saving',41,41);np.savez(d/'field.npz',**data)
        a=data['score'];true=field('survey')['score'][start:]
        for k in [0,7,8,15]:require(np.array_equal(a[...,k,:],true),'natural')
        for j in [2,5,10,13]:require(np.allclose(data['dose'][...,j],data['dose'][...,j+1],rtol=5.e-5,atol=1.e-7),'dose')
        require(all(np.isfinite(v).all()for v in data.values()),'finite')
if __name__=='__main__':
    design=dict(SPEC,cuda=True,windows=LIMITS,details="P4555 component intervention on full U for four separate intervals. arms F, B0-11 cut/matched/reversed, B12-19 triple, F, F, B20-27 triple, B28-35 triple, F. Eligible earlier-computation claim requires appreciable A-B shift and matched improvement vs cut and reversal same as components. Context and name processing themselves remain intact. Read windows need not be additive; judge sign and damage separately.")
    gpu(protocol('windows',design,['survey','engine','windows'],['panel','survey','freeze','measure']),window)
