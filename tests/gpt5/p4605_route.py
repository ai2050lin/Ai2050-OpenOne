from p4605_base import *
@t.no_grad()
def run(p,d):
    sd=U/p['design']['shared']/'local'
    check(sd/'index.json',p['design']['source'])
    doc,log,ids,x,score,group,block=setup62(p,d);del x
    test=p['design']['test']
    if test:check(U/'seal.json',p['design']['seal'])
    ix=np.load(sd/'ix.npz')
    pick=ix['route'][328:] if test else ix['route'][:328]
    rows=[doc['rows'][i] for i in pick];mask,_,last=meta(rows)
    x=t.from_numpy(np.stack([np.load(G/'h19.npy',mmap_mode='r')[pick],np.load(sd/'plus.npy',mmap_mode='r')[np.searchsorted(ix['rows'],pick)]],1)).cuda().flatten(0,1)
    mask=mask.repeat_interleave(2,0);last=last.repeat_interleave(2)
    net=free(block)['net'];rot=free(block)['rot']
    def measure(L,h,sl):
        q,k,v=net.qkv(L,h,rot)
        m=mask[sl];pos=last[sl];i=t.arange(len(h),device='cuda')
        q=q[i,:,pos,:]
        w=(q.unsqueeze(-2)@k.transpose(-1,-2)).squeeze(-2)/128**.5
        w=w.masked_fill(t.arange(33,device='cuda')[None,None]>pos[:,None,None],-t.inf).softmax(-1)
        vec=lambda a:(a.unsqueeze(-2)@v).squeeze(-2).flatten(1)
        taps=[];y=block(L,h,taps=taps)
        err=(vec(w)-taps[1][0][i,pos]).abs().max()
        w=w*m[:,None]
        def diff(a):return a[1::2]-a[::2]
        def piece(a):return diff(a[:,::5].transpose(1,2).flatten(-2))[m[::2]]
        return y,dict(Q=diff(q.flatten(1)),K=piece(k),V=piece(v),M=diff(w.sum(-1)),Y=diff(vec(w))),err
    errors=[]
    for lo in range(19,32,3):
        with group(lo,min(lo+3,32))as L:
            for j,l in enumerate(L,lo):
                vals=[]
                for i in range(0,len(x),16):
                    sl=slice(i,i+16)
                    if j>=26:
                        h,r,e=measure(l,x[sl],sl)
                        x[sl]=h;vals.append(r);errors.append(e)
                    else:x[sl]=block(l,x[sl])
                if vals:np.savez(d/f'{j}.npz',**{k:t.cat([r[k]for r in vals]).cpu().numpy() for k in vals[0]})
            del l
        del L;log('B'+str(lo),1+(lo-19)//3,5)
    err=float(t.stack(errors).max());need(err<.0005,'pre-O')
    save(d/'check.json',dict(err=err,n=len(rows),pieces=int(mask[::2].sum().item())))
if __name__=='__main__':
    k=sys.argv[1];dt=ok5(k);test=sys.argv[2]=='test'
    if test:
        for name,h in jsonread(U/'seal.json')['files'].items():check(U/name,h)
    launch5(sys.argv[-1],run,shared=k,source=sha(dt/'index.json'),test=test,seal=sha(U/'seal.json')if test else None)
