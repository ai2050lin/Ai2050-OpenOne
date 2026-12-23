"""P4558. Same prompts for rolling prediction, route replacement, reversal and query crossover."""
from p4558_base import *
ARMS=['native','sham','late','middle','both','allocation','value','query']
def run(p,d):
    mat=doc();rows=frames();t,old,log=entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        blocks,m,rot=init58(t,net,old,rows,ii)
        meta={};replay=t.zeros((40,len(blocks),2),device='cuda',dtype=t.int32)
        for r in blocks:require(t.equal(r[2],r[2][ii^2]),'Q positions')
        def geometry(h):
            data=gram(t,blocks,3 if h>=8 else 2,mat)
            meta['gram'+str(h)]=data['gram'];meta['edges']=data['edges']
        geometry(0)
        log('prepared',1,41)
        for l in range(40):
            with net.block(l)as layer:
                a=20<=l<36;b=8<=l<20
                active=t.tensor([False,a,a,b,b or a,a,a,a],device='cuda')[None,:,None,None,None]
                for j,r in enumerate(blocks):
                    if l<8:
                        early(t,net,old,layer,r,rot,m,ii,l)
                        continue
                    states,name,k=r[:3];w=name.shape[1];src,angle,s=r[8:]
                    pl=src[0]
                    normal=old.apply(layer,pad(t,states[1]),m,rot)
                    xs=[pad(t,states[q]) for q in [0,2]]
                    z=[readname(t,layer,net,x,m,rot,src,ii)for x in xs]
                    for q,(y,K,V,A,U,Q) in enumerate(z):
                        if j==0:require(t.equal(y,old.apply(layer,xs[q],m,rot)),'natural')
                        _,_,v,B,T,_=z[1-q]
                        if s[q] is None:s[q]=xs[q][ii[:,None],pl][:,None].expand(-1,8,-1,-1)
                        target=None
                        if l<36:
                            values=t.stack([U,U,T,T,T,B@V.float(),A@v.float(),Q],1)
                            target=(values,active)
                        s[q]=propagate(t,net,layer,s[q],(K,V),angle,src,ii,target)
                        replay[l,j,q]=(s[q][:,0]!=y[ii[:,None],pl]).sum()
                    r[0]=[v[:,:w].contiguous()for v in [z[0][0],normal,z[1][0]]]
                if l+1 in [4,8,12,16,20,28,36]:geometry(l+1)
                log('B'+str(l),l+1,41)
                require(not replay[l].any().item(),'suffix replay')
        responses=t.cat([t.cat([r[0][1][ii,r[2][:,-1]][:,None],*(s[:,:,-1]for s in r[10])],1)for r in blocks])
        score=p56.score56(t,net,responses,log).reshape(-1,2,2,17,15)
        meta.update(score=score,replay=replay.cpu().numpy())
        log('saving',41,41);np.savez(d/'field.npz',**meta)
        ref=p56.field('focus')
        require(np.array_equal(score[...,0,:],ref['score'][...,0,:]),'focus F replay')
        require(np.allclose(meta['gram16'][1],ref['gram16'][0,0],rtol=0,atol=2.e-5),'name replay')
        require(all(np.isfinite(x).all()for x in meta.values()),'finite')
if __name__=='__main__':
    spec=dict(SPEC,cuda=True,arms=ARMS,inputs="P4556 frozen focus, 346 species, prompt order common/scientific twice. F natural, C masks earlier name tokens at name queries in B0..7, R=P4557 rolled 256 predicted MLP differences added to C name positions once at hs8. Same inference batches. F and suffix native stream checks. Time and disk budget <=3600s, <=64MiB new.",
      method="Two directions C<-R and R<-C. Replace only name contribution to 7 suffix positions at every applicable layer. Native, self late sham, other late B20..35, middle B8..19, both windows, late allocation at own V, late V at own allocation, opposite-prefix query at own K and V (own trajectory). All other suffix terms evolve. Score columns F, then C streams, then R streams. Record name Gram at depths 0,4,8,12,16,20,28,36.",
      test="Primary G toward other trajectory and natural contrast G relative to C. Compute centered A-B hue errors before averaging prefixes, split forms. Compare V vs allocation paired. Recheck removing pairs with any score sham difference. Require reciprocal late recovery (>0 lower family bounds) in both panels; test if both windows add vs late. Secondarily measure effect of opposing query on R-C after controlling C and F, separately test identity specificity by other names in dedicated intervention. No proof of correct color, necessity or storage location from copying a response.")
    gpu(protocol('joint',spec,['joint']),run)
