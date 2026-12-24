"""Counterfactual Q, name-K and other-K combinations on the held wording. Local only."""
from p4604_associate import meta
from p4604_predict import *
@t.no_grad()
def run(p,d):
    check(O/'split.md',p['design']['protocol2'])
    _,log,ids,x,score,group,block=setup62(p,d);del x
    doc,pnl=get64();sel=pnl['indices'];n=len(sel)
    dr=O/'assoc2/local'
    x=t.from_numpy(np.load(dr/'h19.npy',mmap_mode='c')[:,:,12:16].copy()).cuda().flatten(0,2)
    rows=[doc['rows'][i*16+j]for i in sel for _ in range(4) for j in range(12,16)]
    m,_,last=meta(rows);net=free(block)['net'];rot=free(block)['rot']
    target=np.load(O/'grad2/local/held.npz')['M'].astype(float)
    def calc(L,u,sl):
        q,k,v=net.qkv(L,u,rot)
        length=len(u)//16;idx=t.arange(len(u),device='cuda')
        q=q[idx,:,last[sl],:].reshape(length,4,4,40,1,128)
        k=k.reshape(length,4,4,40,33,128);v=v.reshape_as(k)
        mask=m[sl].reshape(length,4,4,1,33)
        future=t.arange(33,device='cuda')>last[sl].reshape(length,4,4,1,1)
        cells=[]
        for i in range(8):
            qry=q if i&1 else q[:,:1]
            keys=t.where(mask[...,None],k if i&2 else k[:,:1],k if i&4 else k[:,:1])
            w=((qry@keys.transpose(-1,-2)).squeeze(-2)/128**.5).masked_fill(future,-t.inf).softmax(-1)*mask
            cells.append(w.sum(-1))
            if not i:old=w
        dv=v[:,1:]-v[:,:1];dw=w[:,1:]-old[:,1:]
        def weighted(a,b):return (a.unsqueeze(-2)@b).squeeze(-2)
        parts=t.stack([weighted(old[:,1:],dv),weighted(dw,v[:,:1]),weighted(dw,dv)],-2)
        actual=weighted(w[:,1:],v[:,1:])-weighted(old[:,1:],v[:,:1])
        err=(parts.sum(-2)-actual).abs().max()
        return t.stack(cells,-1),parts@parts.transpose(-1,-2),err
    logs=[];writes=[];errs=[]
    for lo in range(19,32,3):
        with group(lo,min(lo+3,32))as L:
            for j,layer in enumerate(L,lo):
                both=[];gr=[]
                for start in range(0,len(x),16):
                    sl=slice(start,start+16)
                    if j>=26:
                        val,a,e=calc(layer,x[sl],sl)
                        both.append(val);gr.append(a);errs.append(e)
                    x[sl]=block(layer,x[sl])
                if both:logs.append(t.cat(both).cpu().numpy());writes.append(t.cat(gr).cpu().numpy())
            del layer
        del L
        log('QK '+str(lo),1+(lo-19)//3,5)
    cells=np.stack(logs,3);gram=np.stack(writes,3)
    err=float(max(np.max(abs(cells[...,0]-target[:,:1])),np.max(abs(cells[...,7]-target))))
    ee=float(t.stack(errs).max())
    print('check',err,ee)
    need(err<.0005 and ee<.0005,'local')
    np.savez(d/'cells.npz',cells=cells,gram=gram)
    save(d/'check.json',dict(replay=err,write=ee))
def stats(tag):
    d=valid(tag);check(O/'split.md',jsonread(d.parent/'offline_plan.json')['design']['protocol2'])
    v=np.load(d/'cells.npz');x=v['cells'][:,1:].astype(float)
    total=x[...,7]-x[...,0];parts=np.zeros(total.shape+(3,))
    for order in itertools.permutations(range(3)):
        src=0
        for j in order:
            dst=src|(1<<j)
            parts[...,j]+=(x[...,dst]-x[...,src])/6;src=dst
    need(abs(parts.sum(-1)-total).max()<1e-5,'split')
    def calc(g):
        q=g.sum((-2,-1))
        return dict(share=(g.sum(-1)/q[...,None]).tolist(),power=(np.diagonal(g,axis1=-2,axis2=-1)/q[...,None]).tolist())
    sel,pairs,Z=groups64();out={}
    for g in [85,98]:
        m=Families(pairs,g).on
        t0=parts[m]
        w=v['gram'][m].astype(float)
        z=t0[...,None]*t0[...,None,:]
        out[str(g)]={k:dict(overall=calc(a.sum(axis=(0,1,2,3,4))),layer=calc(a.sum(axis=(0,1,2,4))),condition=calc(a.sum(axis=(0,2,3,4))))for k,a in [('qk',z),('write',w)]}
        print(g,out[str(g)]['qk']['overall'],out[str(g)]['write']['overall'])
    save(O/'split.json',out)
if __name__=='__main__':
    if sys.argv[-1]=='score':stats(sys.argv[-2])
    else:
        prev();valid('grad2');launch(sys.argv[-1],run,protocol2=sha(O/'split.md'))
