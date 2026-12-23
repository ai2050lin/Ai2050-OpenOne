"""Separate destination attention and name V using a factorial intervention on the original suffix."""
from p4556_internal import *
from p4555_survey import source
from p4555_engine import packpos,propagate
PATHS=['recipient','own','weights','value','both','read20','read28','terminal']
def arm(t,layer,net,x,rot,m,src,ii):
    q,k,v=net.qkv(layer,x,rot)
    out=masked_output(t,layer,q,k,v,m)
    place,allow,name=src
    Q=q.transpose(1,2)[ii[:,None],place].transpose(1,2).float()
    weight=((Q@k.float().transpose(2,3))*layer.self_attn.scaling).masked_fill(~allow,-t.inf).softmax(-1)*name
    return finish(t,layer,x,out),k,v,weight
def collect(p,d,mode):
    t,old,log=entry(d);doc=data();inside=mode=='bridge'
    rows=doc['rows']if inside else read(D/'frames/local/frame.json')['rows']
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        init,m,rot=packed(t,net,old,rows);blocks=[]
        for x,k,_ in init:
            src=source(t,k);angle=packpos(t,rot,src[0],ii)
            last=(t.arange(64,device='cuda')[None,None,None,:]==k[:,5,None,None,None])
            if not inside:require(t.equal(k,k[ii^2]),'same name slots')
            blocks.append([x,k,src,angle,maskset(t,k,m)[1] if inside else m,last,x,None])
        del init
        log('prepared',1,41)
        replay=t.zeros((40,len(blocks)),device='cuda',dtype=t.int32)
        gap=t.zeros((16,len(blocks),8,4),device='cuda')
        meta={}
        for l in range(40):
            if l==16 and not inside:
                ed=edges(doc);meta['edges']=ed
                reps=[[[r[0]],r[1],None,positions(t,r[1],r[0].shape[1])]for r in blocks]
                summaries(t,reps,t.tensor(ed.T,device='cuda'),meta,[0],16)
                del reps
            with net.block(l)as layer:
                active=t.tensor([False,True,True,True,True,l<28,l>=28,True],device='cuda')[None,:,None,None,None]
                for j,r in enumerate(blocks):
                    small,kpos,src,angle,blocked,last,clean,state=r
                    x=pad(t,small);w=small.shape[1];loc=src[0]
                    if l<20 or l>=36:
                        y=old.apply(layer,x,blocked if l<16 else m,rot)
                        b=old.apply(layer,pad(t,clean),m,rot) if inside else y[ii^2]
                        tgt=None
                        if l>=36:_,K,V=net.qkv(layer,x,rot)
                    else:
                        y,K,V,A=arm(t,layer,net,x,rot,m,src,ii)
                        if inside:b,_,T,B=arm(t,layer,net,pad(t,clean),rot,m,src,ii)
                        else:b,T,B=y[ii^2],V[ii^2],A[ii^2]
                        if j==0:require(t.equal(y,old.apply(layer,x,m,rot)),'native reference')
                        r0=A@V.float();aw=B@V.float();av=A@T.float();both=B@T.float()
                        term=r0+(B*last)@T.float()-(A*last)@V.float()
                        values=t.stack([r0,r0,aw,av,both,both,both,term],1)
                        tgt=values,active
                        gap[l-20,j]=t.stack([(v-r0).square().sum((1,2,3))for v in [aw,av,both,term]],1)
                    if l>=20:
                        if state is None:state=x[ii[:,None],loc][:,None].expand(-1,8,-1,-1)
                        r[7]=propagate(t,net,layer,state,(K,V),angle,src,ii,tgt)
                        replay[l,j]=(r[7][:,0]!=y[ii[:,None],loc]).sum()
                    r[0]=y[:,:w].contiguous()
                    if inside:r[6]=b[:,:w].contiguous()
                    else:r[6]=None
                log('B'+str(l),l+1,41)
                require(not replay[l].any().item(),'packed replay')
        E=t.cat([r[7][:,:,-1]for r in blocks])
        if inside:
            known=field('internal')['score']
            target=t.cat([v[6][ii,v[1][:,-1]]for v in blocks])
            e=t.cat([E,target[:,None]],1)
        else:e=E
        s=score56(t,net,e,log).reshape(-1,2,2,e.shape[1],15)
        if not inside:s=np.concatenate([s,s[:,::-1,:,:1]],axis=3)
        meta.update(score=s,replay=replay.cpu().numpy(),gap=gap.cpu().numpy())
        log('saving',41,41);np.savez(d/'field.npz',**meta)
        if inside:require(np.array_equal(s[...,0,:],known[...,1,:]) and np.array_equal(s[...,8,:],known[...,0,:]),'old F and C')
        require(all(np.isfinite(q).all()for q in meta.values()),'finite')
if __name__=='__main__':
    mode=sys.argv[-1];require(mode in ['bridge','focus'],'stage')
    spec=dict(SPEC,cuda=True,arms=PATHS+['donor'],experiment=mode,
      method="Bridge recipient is B0..15 internal cut; donor is natural same prompt. Focus recipient native, donor swapped earlier focus words; same name and all positions. B20..35, seven suffix queries to name span only. A is native post-softmax allocation to each name key, includes competition from other keys. Replace this write by frozen A0V0 (sham), A1V0, A0V1, A1V1, latter in one window only, or donor last name-token summand only. Other heads/positions proceed in recipient including all adaptations. No weight edits. Interprets effect of name contribution conditional on native attention, not Q or K alone. Exact unmodified replay required. Flag any self drift; if >1% rows or changed top, quantify sensitivity before interpretation.",
      test="Report restoration of centered A-B contrast, first per prefix direction then aggregate errors; pooled squared error vs donor over recipient error. Separate common background shift. Claim stronger factor only if advantage CI excludes zero on both panels and in both cue forms with positive gain; no mechanism confirmation from restoring incorrect answers.")
    gpu(protocol(mode,spec,['internal','routes'],['material','frames','internal']),collect,mode)
