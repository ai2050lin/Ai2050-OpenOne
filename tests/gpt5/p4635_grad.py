from p4635_early import *
def selected(doc):
    train=sys.argv[3]=='train'
    assert sys.argv[3]in ['train','test']
    if not train:
        for k,h in read(J/'lock.json')['files'].items():assert sha(ROOT/k)==h,k
    return [i for i,r in enumerate(doc['rows'])if r['train']==train]
def run(doc):
    ix=selected(doc);p=done('early1');rr=[doc['rows'][i]for i in ix]
    x,last=inp(rr);del x
    x=t.from_numpy(np.load(p/'hs14.npy',mmap_mode='r')[ix]).cuda()
    n=t.tensor([o['n']for o in rr],device='cuda')
    mask=mask35(rr)[:,:,None]
    tail=t.arange(s.W,device=x.device)[None,:,None]>=n[:,None,None]+3
    xs=[]
    for j in range(14,40):
        xs.append(x.cpu())
        s.fwd(x,j,32)
        s.log('read B'+str(j),2+int((j-13)*1.1))
    x.requires_grad_(True)
    y=s.score(x,last)[:,:11]
    np.save(s.out/'score.npy',y.detach().cpu().numpy())
    g=t.autograd.grad((y[:,10]-y[:,9]).sum(),x)[0]
    del x,y
    tape=[];audit=[]
    for j in reversed(range(14,40)):
        x=xs.pop().cuda().requires_grad_(True)
        detail=[]
        with s.layers(j)as ls:
            l=ls[0];m=l.self_attn
            for i in range(0,len(x),16):
                r=slice(i,i+16);h=x[r];b=g[r];parts={}
                def tap(k):
                    def save(mod,args,o):parts[k]=o
                    return save
                handles=[m.k_proj.register_forward_hook(tap('K')),m.v_proj.register_forward_hook(tap('V'))]
                try:v=s.block(l,h)
                finally:
                    for w in handles:w.remove()
                # split only new information crossing from name positions to suffix queries
                k,u=parts['K'],parts['V']
                kk,uu,dr=t.autograd.grad(v,(k,u,h),b*tail[r],retain_graph=True)
                dk=t.autograd.grad(k,h,kk*mask[r],retain_graph=True)[0]
                du=t.autograd.grad(u,h,uu*mask[r],retain_graph=True)[0]
                a=t.autograd.grad(v,h,b)[0]
                fresh=dr*mask[r];prev=a*mask[r]-fresh
                def mag(w):return w.square().sum((1,2))
                detail.append(t.stack([mag(q)for q in [dk,du,fresh,prev,a*mask[r],dk+du-fresh]],1))
                b.copy_(a)
        z=t.cat(detail).cpu().numpy();tape.append(z)
        audit.append(float(np.sqrt(z[:,-1].sum()/max(z[:,2].sum(),1e-25))))
        s.log('gradient B'+str(j),32+int((40-j)*2.5))
    assert max(audit)<.001 and t.isfinite(g).all()
    np.save(s.out/'grad.npy',aligned(g,n).cpu().numpy())
    np.save(s.out/'split.npy',np.stack(tape[::-1]))
    write(s.out/'audit.json',dict(ix=ix,err=audit,measures=['key','value','direct','inherited','total','error']))
if __name__=='__main__':launch35(run)
