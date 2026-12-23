"""Independent B13 down rank-four LoRA microlearning on full Qwen suffix; reload in another process."""
from p4585_step import *
import psutil
ARMS85=['random_sci','random_both','svd_sci','svd_both']
def indices(doc):
    pair=t.tensor(doc['selected'],device='cuda')
    return (pair[:,None]*12+t.arange(12,device='cuda')).flatten()
@t.no_grad()
def prefix(ix,x,group,block,log):
    h=x[ix];del x
    saved=[]
    for i in range(14):
        with group(i,i+1)as layers:
            for part in h.split(24):
                taps=[]if i==13 else None
                part.copy_(block(layers[0],part,taps=taps))
                if taps:saved.append(taps[-1][0])
        if i%3==1:log('prefix B'+str(i),i+1,170)
    return h,t.cat(saved)
def adapters(a,b,h):
    return (h@a.transpose(1,2))@b.transpose(1,2)
def initial(n):
    t.manual_seed(4585)
    a,dd=t.load(GR/'B13D.pt',weights_only=True,map_location='cuda')
    q,r=t.linalg.qr(a.transpose(1,2))
    _,z=t.linalg.qr(dd.transpose(1,2))
    _,_,v=t.linalg.svd(z@r.transpose(1,2))
    S=v[:,:4]@q.transpose(1,2)
    R=t.linalg.qr(t.randn(17408,4,device='cuda')).Q.T[None].expand(n,-1,-1)
    return t.cat([R,R,S,S]),t.zeros(4*n,5120,4,device='cuda')
def fit85(p,d):
    doc,log,ids,x,score,group,block=data(p,d)
    ix=indices(doc)
    src=ix.view(-1,6)[:,[0,3]].flatten()
    base,up=prefix(src,x,group,block,log)
    del x
    # Flatten arms: original scientific, then dual, then both initialization controls.
    n=len(ix)//6;W=doc['width']
    question=t.arange(2*n,device='cuda')
    taught=t.cat([question[::2],question,question[::2],question])
    who=t.cat([t.arange(n,device='cuda')+j*n if j%2==0 else question//2+j*n for j in range(4)])
    wt=t.where((who//n)%2==0,1.,.5)
    read=src[taught];A,B=initial(n)
    state={}
    @contextlib.contextmanager
    def layer(i):
        if i in state:
            L,weights=state[i]
            L.load_state_dict({k:a.to(device='cuda',dtype=t.float32) for k,a in weights.items()},assign=True)
            L.requires_grad_(False)
            try:yield L
            finally:L.to_empty(device='meta')
        else:
            with group(i,i+1)as ls:
                L=ls[0]
                # Cache only the original BF16 tensors, never adapters or graph.
                if i<23 or (i<29 and psutil.virtual_memory().available>7*2**30):
                    target='cuda' if i<23 else 'cpu'
                    state[i]=L,{k:a.to(t.bfloat16).to(target)for k,a in L.state_dict().items()}
                yield L
    count=14
    tmp=ROOT/'tests/gpt5_temp'/('p4585_'+p['stage'])
    tmp.mkdir(exist_ok=False)
    for epoch in range(3):
        A=A.detach().requires_grad_();B=B.detach().requires_grad_()
        out=base[taught]+adapters(A[who],B[who],up[taught])
        tape=[]
        h=out.detach().clone()
        with t.no_grad():
            for i in range(14,40):
                if psutil.virtual_memory().available>5*2**30:
                    tape.append(h.cpu())
                else:
                    fn=tmp/f'h{i}.npy'
                    np.save(fn,h.cpu().numpy());tape.append(fn)
                with layer(i)as L:
                    for c in h.split(12):c.copy_(block(L,c))
                count+=1
                if i%6==3:log(f'train{epoch} F{i}',count,170)
        h.requires_grad_()
        scores=score(h,read)
        values=margin(scores)
        need(t.isfinite(scores).all(),'training scores')
        if epoch==0:
            ref=np.load(GR/'scores.npy')[read.cpu().numpy()]
            need(np.allclose(scores.detach().cpu().numpy(),ref,atol=.0005),'initial')
        np.save(d/f'train{epoch}.npy',scores.detach().cpu().numpy())
        print('mean training margin',epoch,values.detach().mean().item())
        g=t.autograd.grad((values*wt).sum(),h)[0]
        del h,scores,values
        for i in range(39,13,-1):
            x0=tape.pop()
            if isinstance(x0,Path):
                f=x0;x0=t.from_numpy(np.load(f));f.unlink()
            with layer(i)as L:
                for j in range(0,len(g),12):
                    v=x0[j:j+12].cuda().requires_grad_()
                    y=block(L,v)
                    g[j:j+12]=t.autograd.grad(y,v,g[j:j+12])[0]
            count+=1
            if i%6==2:log(f'train{epoch} adjoint{i}',count,170)
        ga,gb=t.autograd.grad(out,(A,B),g)
        norm2=ga.square().sum((1,2))+gb.square().sum((1,2))
        need(t.isfinite(norm2).all()and (norm2>0).all(),'gradient')
        rate=t.minimum(2.5/norm2,.5/norm2.sqrt())
        A=A.detach()+rate[:,None,None]*ga
        B=B.detach()+rate[:,None,None]*gb
        np.save(d/f'update{epoch}.npy',t.stack([rate,norm2,rate*norm2],1).cpu().numpy())
        t.save(dict(A=A.cpu(),B=B.cpu(),arms=ARMS85,who=who.cpu(),rows=read.cpu(),epoch=epoch+1),d/f'adapter{epoch+1}.pt')
        log(f'update {epoch+1}',count,170)
    state.clear()
    tmp.rmdir()
@t.no_grad()
def reload85(p,d):
    doc,log,ids,x,score,group,block=data(p,d)
    ix=indices(doc)
    base,up=prefix(ix,x,group,block,log)
    del x
    saved=t.load(R85/'train1/local/adapter3.pt',weights_only=True,map_location='cuda')
    A,B=saved['A'],saved['B']
    n=len(ix)//6;W=doc['width']
    need(saved['arms']==ARMS85 and len(A)==4*n,'shapes')
    # Each copy sees all 12 questions, without any prompt-conditional gating.
    reps=t.arange(len(A),device='cuda')%n//2
    q=ix.view(-1,12)[reps].flatten()
    result=[base]
    for i in range(0,len(A),8):
        index=reps[i:i+8]
        add=adapters(A[i:i+8],B[i:i+8],up.view(-1,12*W,17408)[index])
        result.append((base.view(-1,12*W,5120)[index]+add).view(-1,W,5120))
    del up
    vals=t.cat(result);del result
    log('reloaded',14,40)
    for i in range(14,40):
        with group(i,i+1)as ls:
            for c in vals.split(24):c.copy_(block(ls[0],c))
        if i%2:log('validation B'+str(i),i+1,40)
    allix=t.cat([ix,q])
    s=t.cat([score(vals[j:j+24],allix[j:j+24])for j in range(0,len(vals),24)]).cpu().numpy()
    drift=abs(s[:len(ix)]-np.load(GR/'scores.npy')[ix.cpu().numpy()]).max()
    need(drift<.0005 and np.isfinite(s).all(),'reload control')
    np.savez(d/'scores.npz',base=s[:len(ix)].reshape(-1,12,11),arm=s[len(ix):].reshape(4,-1,2,12,11))
    print('reload base drift',drift)
if __name__=='__main__':
    tag=sys.argv[-1];train=tag.startswith('train')
    launch(tag,fit85 if train else reload85,arms=ARMS85,commit=checkgrad(),adapter=sha(R85/'adapter.md'),
           reload=None if train else sha(verify85('train1')/'adapter3.pt'))
