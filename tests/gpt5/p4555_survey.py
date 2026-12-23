"""Natural paired cue variation. Native read, per-head attention mass and conditional V decomposition."""
from p4555_base import *
NAMES='all content mass'.split()
WINDOWS=[(0,4),(4,12),(12,20),(20,28),(28,36),(36,40)]
def source(t,k):
    col=t.arange(64,device='cuda')[None,None,None,:]
    loc=k[:,6:7]+t.arange(7,device='cuda')
    return loc,col<=loc[:,None,:,None],(col>=k[:,4,None,None,None])&(col<k[:,6,None,None,None])
def attend(t,net,layer,x,mask,rot,src,ii):
    loc,allow,c=src
    q,k,v=net.qkv(layer,x,rot)
    out=masked_output(t,layer,q,k,v,mask)
    query=q.transpose(1,2)[ii[:,None],loc].transpose(1,2).float()
    weights=((query@k.float().transpose(2,3))*layer.self_attn.scaling).masked_fill(~allow,-t.inf).softmax(-1)
    a=weights*c
    return out,a@v.float(),a.sum(-1,keepdim=True)
def parts(t,u,w):
    # Exact symmetric factorization of A-B. Per order, name register, head, suffix position.
    def split(x):
        a=x[::2];b=x[1::2];return (a+b)*.5,a-b
    m,dm=split(w);v,dv=split(u/w)
    return m*dv,dm*v
def alignment(t,u,w):
    val,mass=parts(t,u,w)
    delta=u[::2]-u[1::2]
    mat=t.stack([delta,val,mass],0).reshape(3,2,2,40,7,128)
    a,b=mat.unbind(2)
    def inner(x,y):return (x*y).sum((-1,-2))
    A=inner(a,a);B=inner(b,b);prod=inner(a,b)
    cos=prod/(A*B).sqrt().clamp_min(1.e-25)
    cross=inner(a,b.flip(1))/(A*B.flip(1)).sqrt().clamp_min(1.e-25)
    return t.stack([cos.mean(1),cross.mean(1),A.mean(1),B.mean(1),prod.mean(1)],-1).permute(1,0,2)
def collect(p,d):
    t,old,log=entry(d);rec=panel();rows=rec['rows']
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        chunks,mask,rot=packed(t,net,old,rows)
        for row in chunks:row[2]=source(t,row[1])
        out=t.empty((len(chunks),40,40,3,5),device='cuda')
        log('prepared',1,41)
        for l in range(40):
            with net.block(l)as layer:
                for j,row in enumerate(chunks):
                    start=row[0];x=pad(t,start)
                    o,v,w=attend(t,net,layer,x,mask,rot,row[2],ii)
                    out[j,l]=alignment(t,v,w)
                    y=finish(t,layer,x,o)
                    if j==0:
                        a,b=parts(t,v,w)
                        require(t.allclose(a+b,v[::2]-v[1::2],rtol=2e-5,atol=2e-5) and t.equal(y,old.apply(layer,x,mask,rot)),'native algebra')
                    row[0]=y[:,:start.shape[1]].contiguous()
                log('B'+str(l),l+1,41)
        last=t.cat([x[ii,k[:,-1]]for x,k,_ in chunks])
        scores=native_scores(t,net,last[:,None],log)[:,0].reshape(-1,2,2,2,2,15)
        data=dict(score=scores,head=out.reshape(-1,2,40,40,3,5).cpu().numpy())
        keep=np.array([v['original']for v in rec['recs'] if v['part']=='main'])
        s0,s1,_=rec['idx']
        oldscores=np.load(SRC53/'natural/local/field.npz')['pairs'].reshape(-1,2,2,2,15)[keep,::-1]
        natural=scores[s0:s0+s1,:,:,0]
        require(np.isfinite(data['head']).all()and np.isfinite(scores).all(),'finite')
        log('saving',41,41);np.savez(d/'field.npz',**data)
        require(np.array_equal(natural,oldscores),'exact previous common')
if __name__=='__main__':
    spec=dict(SPEC,cuda=True,windows=WINDOWS,formula="Group each matched pair into eight rows (order x register x subject). For each native head compare A-B writes into all 7 aligned suffix slots, common vs scientific in same list. U=m vbar, dU=avg(m) dvbar + dm avg(vbar). Compare per-head direction eliminating scale, mass component, conditional content; save per-pair cosine by order and opposite order, energy and dot. Select 4 heads per block on dev families by mean across registers and genera of cross-order conditional-content cosine minus lexical input control (same offset across heads, no effect on sorting). Compare matched typical energy control from nonselected lower half, and all heads. No claim unless positive lower over controls in both registers including same-color; same-genus behavior separately. No weight change, old common scores exact before analyzing.")
    gpu(protocol('survey',spec,['survey'],['panel']),collect)
