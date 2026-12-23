"""Amplitude, cross-prefix prediction and within-register length control. Local frozen model."""
from p4555_engine import *
STEPS=[0,4,8,12,16,20]
def collect(p,d):
    t,old,log=entry(d);rec=panel()
    start,n,_=rec['idx']
    require(n==109,'main')
    rows=rec['rows'][start*16:(start+n)*16]+read(D/'balanced/local/input.json')['rows']
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        init,mask,rot=packed(t,net,old,rows)
        chunks=[]
        for x,k,_ in init:
            src=source(t,k)
            chunks.append([x,src,packpos(t,rot,src[0],ii),None])
        del init
        require(len(chunks)==507,'chunks')
        sim=t.zeros((len(chunks),len(STEPS),2),device='cuda')
        cond=t.tensor([False]+[True]*7,device='cuda')[None,:,None,None,None]
        dose=t.zeros((40,len(chunks),8,8),device='cuda')
        log('prepared',1,41)
        replay=t.zeros((40,len(chunks)),device='cuda',dtype=t.int32)
        for l in range(40):
            with net.block(l)as layer:
                for j,row in enumerate(chunks):
                    small,src,angle,state=row
                    x=pad(t,small);loc=src[0]
                    if l in STEPS:
                        z=(src[2][:,0].float()@x.float())[:,0]
                        az=t.nn.functional.normalize(z,dim=-1)
                        diff=az[::2]-az[1::2]
                        sim[j,STEPS.index(l)]=t.nn.functional.cosine_similarity(diff[::2],diff[1::2],dim=-1)
                    y,k,v,u,w=natural(t,net,layer,x,mask,rot,src,ii)
                    if j==0:require(t.equal(y,old.apply(layer,x,mask,rot)),'full replay')
                    if l>=12:
                        if state is None:state=x[ii[:,None],loc][:,None].expand(-1,8,-1,-1)
                        target=None
                        if l<36:
                            M=(u+u[ii^1])*.5;dev=u-M
                            h=aligned(t,dev[ii^2],dev.square().sum((1,2,3),keepdim=True))
                            values=t.stack([u,M,M+.125*h,M-.125*h,M+.25*h,M-.25*h,M+h,M-h],1)
                            target=(values,cond)
                            dose[l,j]=((values-M[:,None])*cond).square().sum((2,3,4))
                        row[3]=propagate(t,net,layer,state,(k,v),angle,src,ii,target)
                        replay[l,j]=(row[3][:,0]!=y[ii[:,None],loc]).sum()
                    row[0]=y[:,:small.shape[1]].contiguous()
                log('B'+str(l),l+1,41)
                if l>=12:require(not replay[l].any().item(),'packed suffix not identical '+str(replay[l].sum().item()))
        E=t.cat([r[3][:,:,-1]for r in chunks])
        data=dict(score=score55(t,net,E,log).reshape(-1,2,2,2,8,15),sim=sim.cpu().numpy(),
            dose=dose.cpu().numpy(),replay=replay.cpu().numpy())
        log('saving',41,41);np.savez(d/'field.npz',**data)
        require(all(np.isfinite(v).all()for v in data.values()),'finite')
        for i in [2,4,6]:
            require(np.allclose(data['dose'][...,i],data['dose'][...,i+1],rtol=5.e-5,atol=1.e-7),'paired dose')
        ref=field('components')['score'][:n].reshape(n*2,2,2,2,8,15)
        require(np.array_equal(np.take(data['score'][:2*n],[0,1,6,7],axis=-2),ref[...,:4,:]),'main repeat')
if __name__=='__main__':
    spec=dict(SPEC,cuda=True,extra="Exploratory after negative G on 109 full-dose list pairs. Keep both old lists and add 289 disjoint old-roster pairs with no list and equal owner lengths, fixed two new prefixes. Each chunk has two orders or two prefixes. B12..35 as components, F cut matched/reversed at 1/8, 1/4 and 1, norm per block as before. No fitting to outcomes. Aggregate list forms or two prefixes within pair, family bootstrap. Report actual answers and losses. Do not count repeat as evidence. Require W>.5 and G>0 and gap>0 lower 95% both receiver forms and same colors for local improvement. For new no-list predict on second prefix if right donor closer at quarter dose using sign of first prefix normalized mean-name A-B cosine across forms at hs12/20 vs hs0 and always matched. Require positive paired lower bound vs both baselines, separately in both receivers. Other positions exploratory. No identity claim on cue length or aggregate similarity.")
    gpu(protocol('dose',spec,['survey','engine','dose'],['balanced','panel','survey','components','effects']),collect)
