from p4641_base import *
@t.no_grad()
def run(rr):
    fit=False
    if not fit:
        lock=read(Z/'external.json')
        for k,h in lock['files'].items():assert sha(ROOT/k)==h,k
        assert lock['time']<read(s.out/'plan.json')['start']
    ii=[i for i,o in enumerate(rr)if (o['train']and o['q']==0 if fit else not o['train'] and o['q']==1)]
    rows=[rr[i]for i in ii];u,last=inp(rows);del u
    x=t.from_numpy(np.load(valid39('early1')/'hs20.npy',mmap_mode='r')[ii]).cuda()
    mask=mask35(rows);end=t.arange(s.W,device='cuda')[None,:]==(mask.sum(1)[:,None]+2)
    assert (end&mask).sum()==len(rows)
    diff=mask.float()-2*end.float();masks=[None,diff,-diff]
    states=[x]
    for j in range(20,40):
        if j==28:states+=[x.clone()for _ in masks[1:]]
        with s.layers(j)as ls:
            l=ls[0]
            for i in range(0,len(x),32):
                a=slice(i,i+32)
                for v,m in zip(states,masks):
                    if j==28 and m is not None:h=l.self_attn.v_proj.register_forward_hook(lambda mod,args,y:y*(1-.75*m[a,:,None]))
                    try:v[a]=s.block(l,v[a])
                    finally:
                        if j==28 and m is not None:h.remove()
        s.log('position B'+str(j),4+int(4.8*(j-20)))
    out=t.stack([s.score(v,last)[:,:11]for v in states]).cpu().numpy()
    err=float(abs(out[0]-np.load(M/'matrix.npy').reshape(-1,2,11)[ii,0]).max())
    assert err<.002 and np.isfinite(out).all(),err
    np.save(s.out/'y.npy',out)
    write(s.out/'audit.json',dict(ix=ii,replay=err,lock=None if fit else sha(Z/'external.json')))
if __name__=='__main__':run41(run)

