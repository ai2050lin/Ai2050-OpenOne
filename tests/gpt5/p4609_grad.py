"""Seal first-order predictions from each independent pre-colour state."""
import p4609_stream as s
from p4609_stream import t,np,sha,read,write,O,R,ROOT
def bank(src):
    return np.load((src if s.tag=='glm'else O/'assoc2/local')/'h19.npy',mmap_mode='c')
def gram(a):
    # [4,16,w,f] -> all position pairs. Mask padding even for separate factor metrics.
    z=a.flatten(1,2)
    return (z@z.transpose(-2,-1)).view(4,16,s.W,16,s.W).transpose(2,3)
def cosine(k):
    q=k.diagonal(dim1=-2,dim2=-1).clamp_min(1e-30).sqrt()
    return k/q.unsqueeze(-1)/q.unsqueeze(-2)
def compute():
    e=s.verify(s.sys.argv[3]);w=s.W;h=s.H;out=s.out
    rows=bank(e)
    x=t.empty(2048,w,h,device='cuda')
    s.init_scores()
    resume=len(s.sys.argv)>4
    if not resume:
        with t.no_grad(),s.layers(19)as L:
            for i in range(32):
                for j in range(4):
                    x[64*i+16*j:64*i+16*j+16]=s.block(L[0],t.from_numpy(rows[i,j]).cuda())
    s.log('B19',5)
    cuts=list(range(20,40,4))
    tmp=ROOT/'tests/gpt5_temp'/('p4609_'+out.name)
    if resume:
        assert s.tag=='qwen' and s.sys.argv[4]=='qg1'
        tmp=tmp.with_name('p4609_qg1')
        assert tmp.resolve().parent==(ROOT/'tests/gpt5_temp').resolve()
        assert read(R/'qg1/plan.json')['seal']==sha(R/'seal.json')
        write(out/'resume.json',{str(l):sha(tmp/f'{l}.npy') for l in cuts})
        x.copy_(t.from_numpy(np.load(tmp/'36.npy')))
    else:tmp.mkdir()
    with t.no_grad():
        for lo in ([36] if resume else cuts):
            if not resume:np.save(tmp/f'{lo}.npy',x.cpu().numpy())
            for l in range(lo,lo+4):s.fwd(x,l)
            s.log('read '+str(lo),10+(lo-20))
    score=s.score(x.requires_grad_(True),s.last[:,None].expand(-1,4,-1).reshape(-1))
    y=score.detach().cpu().numpy().reshape(32,4,16,11)
    np.save(out/'base.npy',y)
    if s.tag=='qwen':
        ref=O/'grad2/local/scores.npy'
        assert sha(ref)==read(O/'final.json')['files']['tests/gpt5/result/p4604/grad2/local/'+ref.name]
        if resume:assert np.max(abs(y-np.load(R/'qg1/base.npy')))<.001
        err=float(abs(y-np.load(ref)).max());print('baseline error',err,flush=True);assert err<.001
    else:err=None
    z=t.tensor([v['new']for v in s.doc['pairs']],device='cuda').repeat_interleave(64)
    m=score.gather(1,z[:,None]).squeeze(1)-score.masked_fill(z[:,None]==t.arange(11,device='cuda'),-t.inf).max(-1).values
    grad=t.autograd.grad(m.sum(),x)[0]
    del x,score,m
    for lo in reversed(cuts):
        f=tmp/f'{lo}.npy'
        source=t.from_numpy(np.load(f)).cuda();f.unlink()
        with s.layers(lo,4)as ls:
            for a,g in zip(source.split(16),grad.split(16)):
                u=a.detach().requires_grad_(True);v=u
                for l in ls:v=s.block(l,v)
                g.copy_(t.autograd.grad(v,u,g)[0])
                del u,v
            del a,g
        del source
        s.log('back '+str(lo),33+3*(36-lo))
    tmp.rmdir()
    grad=grad.view(32,4,16,w,h)
    assert t.isfinite(grad).all()
    b=[];a0=[];metrics=[]
    with t.no_grad(),s.layers(19)as L:
        for i in range(32):
            u=t.stack([s.tapped(L[0],t.from_numpy(rows[i,j]).cuda())[1]for j in range(4)])
            d=grad[i]
            valid=t.arange(w,device='cuda')<=s.last[i,:,None]
            assert d[:,~valid].abs().max().item()==0 if (~valid).any() else True
            u=u*valid[None,:,:,None]
            a=gram(u);r=gram(d)
            k=(a*r).sum((-1,-2))
            # CKA over all positions and over names. No pooling across prompts.
            def cka(g):return cosine(g.square().sum((-1,-2)))
            nm=s.mask[i]
            vis=nm[None,:,None,:,None]&nm[None,None,:,None,:]
            ks=t.stack([k,cosine(k),cka(a),cka(r),cka(a*vis),cka(r*vis),(a*r*vis).sum((-1,-2))])
            metrics.append(ks.cpu().numpy())
            norm=k.diagonal(dim1=-2,dim2=-1)[:,[0,6]]
            assert norm.min()>0
            b.append((d[:,[0,6]]*(6/norm[:,:,None,None])).cpu().numpy())
            a0.append(u[:,[0,6]].cpu().numpy())
            if i%8==0:s.log('kernel '+str(i),84+i//2)
    k=np.stack(metrics)
    assert np.isfinite(k).all()
    np.savez(out/'factors.npz',a=np.stack(a0),b=np.stack(b))
    p=k[:,0][:,:,:,[0,6]].transpose(0,1,3,2)
    p=6*p/np.stack([p[:,:,0,0],p[:,:,1,6]],-1)[...,None]
    shallow=np.load(e/'early.npz')
    def sim(x):
        y=x.astype('float64');y/=np.linalg.norm(y,axis=-1,keepdims=True)
        return y@y.swapaxes(-1,-2)
    sims=[]
    for i in range(32):
        r=s.rr[16*i:16*i+16]
        q=[set(v['ids'][v['start']:v['end']])for v in r]
        sims.append([[len(u&v)/len(u|v)for u in q]for v in q])
    np.savez(out/'predict.npz',metrics=k,pred=p,hs8=sim(shallow['x8']),hs0=sim(shallow['x0']),lex=np.array(sims))
    write(out/'receipt.json',dict(base_error=err,early=sha(e/'done.json'),forecast=sha(out/'predict.npz'),factors=sha(out/'factors.npz')))
if __name__=='__main__':s.launch(compute)
