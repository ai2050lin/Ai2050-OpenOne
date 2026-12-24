"""Which teaching positions cause shared parameter interference? No receiver gating."""
import p4609_stream as s
from p4609_grad import bank
from p4609_stream import t,np,read,write,sha,R
@t.no_grad()
def run():
    assert s.tag=='qwen'
    e=s.verify('qe1');g=s.verify('qg2');a=s.verify('qa1')
    write(s.out/'inputs.json',{p.name:sha(p/'done.json')for p in (e,g,a)}|dict(protocol=sha(R/'source.md')))
    src=bank(e);s.init_scores()
    with np.load(g/'factors.npz')as f:aa=f['a'][:,0];bb=f['b'][:,0]
    k=np.load(g/'predict.npz')['metrics'][:,0,0]
    z=t.empty((32,5,2,16,s.W,s.H),device='cuda')
    rel=[];errs=[];pred=[]
    with s.layers(19)as L:
        for i in range(32):
            x,u=s.tapped(L[0],t.from_numpy(src[i,0]).cuda())
            ac=t.from_numpy(aa[i]).cuda();adj=t.from_numpy(bb[i]).cuda()
            pos=t.arange(s.W,device='cuda')
            S=t.stack([pos>=s.rr[i*16+j]['end']for j in [0,6]])
            N=s.mask[i,[0,6]]
            first=(pos==0).expand_as(S)
            split=t.stack([S,~S,N,first,~first]).float()
            gram=(ac@ac.transpose(1,2))*(adj@adj.transpose(1,2))
            norm=t.einsum('mij,ijr,mir->mi',split,gram,split).sqrt()
            full=gram.sum((-1,-2)).sqrt()
            split[2]*=(full/norm[2])[:,None]
            rel.append((norm/full).cpu().numpy())
            v=adj[None]*split[...,None]
            cross=u.flatten(0,1)@ac.transpose(1,2)
            changes=cross@v
            errs.append(float(abs(changes[:2].sum(0)-cross@adj).max()))
            errs.append(float(abs(changes[3:].sum(0)-cross@adj).max()))
            z[i]=x+changes.reshape(5,2,16,s.W,s.H)
            # Gradients from the two original academic-name prompts, scaled back to dm/dW.
            truth=t.tensor(k[i,[0,6],[0,6]],device='cuda')
            pred.append((((ac[None,:,None]@ac[None,None].transpose(-1,-2))*
                         (v[:,:,None]@adj[None,None].transpose(-1,-2))).sum((-1,-2))*truth/6).cpu().numpy())
            if i%8==0:s.log('split '+str(i),4+i//2)
    assert max(errs)<.001
    np.savez(s.out/'split.npz',forecast=pred,ratio=rel,err=errs)
    write(s.out/'pre.json',dict(hash=sha(s.out/'split.npz'),time=s.time.strftime('%F %T')))
    y=z.view(-1,s.W,s.H)
    for j in range(20,40):
        s.fwd(y,j);s.log('block '+str(j),18+4*(j-20))
    ix=s.last[:,None,None,:].expand(-1,5,2,-1).reshape(-1)
    effect=s.score(y,ix).cpu().numpy().reshape(32,5,2,16,11)
    assert np.isfinite(effect).all()
    np.save(s.out/'effect.npy',effect)
if __name__=='__main__':s.launch(run)
