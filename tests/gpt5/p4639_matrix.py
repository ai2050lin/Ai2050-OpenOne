from p4639_base import *
@t.no_grad()
def early(rr):
    x,last=inp(rr);n=t.tensor([r['n']for r in rr],device=x.device)
    mask=mask35(rr);f={}
    for j in range(21):
        if j in (0,8,14,20):
            f['x'+str(j)]=t.stack([s.pool(x,mask),x[t.arange(len(x),device=x.device),n+2],x[t.arange(len(x),device=x.device),last]],1).cpu().numpy()
        if j==20:break
        s.fwd(x,j,36);s.log('matrix B'+str(j),4+j*4)
    np.savez(s.out/'feat.npz',**f)
    np.save(s.out/'hs20.npy',x.cpu().numpy())
@t.no_grad()
def late(rr):
    train=sys.argv[2]=='fit1'
    if not train:
        for k,h in read(M/'lock.json')['files'].items():assert sha(ROOT/k)==h,k
    ii=[i for i,o in enumerate(rr)if (o['train']and o['q']==0)==train]
    rows=[rr[i]for i in ii]
    u,last=inp(rows);del u
    x=t.from_numpy(np.load(valid39('early1')/'hs20.npy',mmap_mode='r')[ii]).cuda()
    mask=mask35(rows)
    for j in range(20,40):
        if j==28:z=x.clone()
        with s.layers(j)as ls:
            l=ls[0]
            for i in range(0,len(x),32):
                a=slice(i,i+32);x[a]=s.block(l,x[a])
                if j<28:continue
                if j==28:h=l.self_attn.v_proj.register_forward_hook(lambda m,args,v:v*(1-.75*mask[a,:,None]))
                try:z[a]=s.block(l,z[a])
                finally:
                    if j==28:h.remove()
        s.log('joint B'+str(j),4+int(4.8*(j-20)))
    scores=t.stack([s.score(v,last)[:,:11] for v in [x,z]])
    assert scores.isfinite().all()
    np.save(s.out/'y.npy',scores.cpu().numpy())
    write(s.out/'audit.json',dict(ix=ii,lock=None if train else sha(M/'lock.json')))
if __name__=='__main__':run39(early if sys.argv[2]=='early1' else late)
