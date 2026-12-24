"""Colour-free association at B7. Log actual name V and attention only on discovery inputs."""
from p4604_base import *
def meta(rows):
    pos=t.arange(33,device='cuda')
    a,b,c=[t.tensor(v,device='cuda')for v in [[r['start']for r in rows],[r['end']for r in rows],[len(r['ids'])-1 for r in rows]]]
    mask=(a[:,None]<=pos)&(pos<b[:,None])
    return mask,b-1,c
def pool(x,m):
    return (m.float()[:,None]@x).squeeze(1)/m.sum(1,keepdim=True)
def getx(x,fields):
    mask,end,last=fields;ii=t.arange(len(x),device='cuda')
    return t.stack([pool(x,mask),x[ii,end],x[ii,last]],1)
def route(L,h,fields,block):
    m,end,last=fields;g=free(block);net=g['net']
    q,k,v=net.qkv(L,h,g['rot'])
    idx=t.arange(len(h),device='cuda')
    a=q[idx,:,last,:]
    logits=(a.unsqueeze(2)@k.transpose(2,3)).squeeze(2)/(128**.5)
    weight=logits.masked_fill(t.arange(33,device='cuda')>last[:,None,None],-t.inf).softmax(-1)
    # Confirm the QK calculation by reconstructing the native pre-O vector at the last usable position.
    if v.shape[1]!=40:raise ValueError(v.shape)
    raw=(weight.unsqueeze(2)@v).squeeze(2).flatten(1)
    taps=[];out=block(L,h,taps=taps)
    e=(raw-taps[1][0][idx,last]).abs().max()
    return out,pool(taps[0][1],m),(weight*m[:,None]).sum(-1),e
def sweep(x,rows,group,block,log,st=19,off=0,total=12):
    fields=meta(rows);V=[];M=[];errors=[]
    for lo in range(st,32,3):
        with group(lo,min(lo+3,32))as layers:
            for j,L in enumerate(layers,lo):
                vv=[];mm=[]
                for i in range(0,len(x),16):
                    sl=slice(i,i+16)
                    if j<26:x[sl]=block(L,x[sl])
                    else:
                        z,u,m,e=route(L,x[sl],[v[sl]for v in fields],block)
                        x[sl]=z;vv.append(u);mm.append(m);errors.append(e)
                if j>=26:V.append(t.cat(vv).cpu().numpy());M.append(t.cat(mm).cpu().numpy())
            del L
        del layers
        log('read '+str(lo),off+(lo-st)//3+1,total)
    err=float(t.stack(errors).max());print('qk',err)
    need(err<.0005,'qk')
    return dict(V=np.stack(V,1),M=np.stack(M,1),err=err)
@t.no_grad()
def run(p,d):
    doc,log,ids,x,score,group,block=setup62(p,d)
    _,panel=get64();sel=panel['indices'];ne=panel['neutral'];n=len(sel)
    net=free(block)['net'];emb=net.load('model.embed_tokens')
    u=emb(t.tensor([r['ids']+[0]*(33-len(r['ids']))for r in ne],device='cuda')).float()
    emb.to_empty(device='meta')
    which=np.r_[np.arange(82*16).reshape(82,16)[:,[0,3,6,9]].ravel(),(np.array(sel)[:,None]*16+np.arange(16)).ravel()]
    rr=[doc['rows'][i]for i in which];mh=meta(rr);mn=meta(ne)
    np.save(d/'x0.npy',getx(x[which],mh).cpu().numpy())
    x=t.cat([u,x[which]],0);del u
    for lo,hi in [(0,4),(4,7)]:
        with group(lo,hi)as layers:
            for h in x.split(16):
                for L in layers:h.copy_(block(L,h))
            del L,h
        del layers;log('prefix '+str(lo),1+lo//4,12)
    N=len(ne);out=t.empty((len(rr),4,33,5120),device='cuda')
    v=[];a=[];nr=[]
    with group(7,8)as L:
        for i in range(0,N,8):
            sl=slice(i,i+8);taps=[]
            h=block(L[0],x[sl],taps=taps)
            h=pool(h,mn[0][sl]);b0=pool(taps[-1][0],mn[0][sl])
            T=b0[:4].double()
            pair=doc['pairs'][i//8]
            expected=[nick for plant in pair['ab']for nick in plant['names']]
            actual=[r['text'].splitlines()[-1] for r in ne[i:i+8]]
            need(actual==expected*2,'name order')
            labels=t.tensor([0,1,0,-1],dtype=t.double,device='cuda')
            c=t.linalg.solve(T@T.T,labels)
            vec=(T.T@c).float();target=(h[0]-h[2])*.5
            need(float(abs(T@vec.double()-labels).max())<1e-4,'semantic key')
            sham=target.roll(137);sham-=target*(sham@target)/(target@target);sham*=target.norm()/sham.norm()
            V=t.stack([target*0,target,-target,sham])
            a.append(vec);v.append(V)
            nr.append(h[:,None,:]+(b0@vec)[:,None,None]*V)
        a=t.stack(a);v=t.stack(v)
        nr=t.stack(nr)
        need(t.isfinite(nr).all().item(),'finite')
        np.savez(d/'assoc.npz',key=a.cpu().numpy(),value=v.cpu().numpy(),neutral=nr.cpu().numpy())
        # Reuse persisted factors, no name lookup within each model.
        banks=np.load(d/'assoc.npz');a=t.from_numpy(banks['key']).cuda();v=t.from_numpy(banks['value']).cuda()
        errors=[]
        for i in range(0,len(rr),16):
            sl=slice(i,i+16);taps=[]
            h=block(L[0],x[N:][sl],taps=taps);xx=taps[-1][0]
            idx=which[sl]//16
            val=(xx@a[idx,:,None])
            out[sl]=h[:,None]+val[:,None]*v[idx,:,None,:]
            if i==0:
                dense=v[0,1,:,None]@a[0,None,:]
                errors.append(float(abs(xx[0]@dense.T-val[0]*v[0,1]).max()));del dense
        del h,taps,xx
    del L,x
    need(max(errors)<.0005,'dense')
    log('associated',3,12)
    x=out.flatten(0,1);del out
    np.save(d/'x8.npy',getx(x,[f.repeat_interleave(4,0)for f in mh]).cpu().numpy().reshape(len(rr),4,3,-1))
    for lo in range(8,19,3):
        with group(lo,min(lo+3,19))as layers:
            for chunk in x.split(16):
                for L in layers:chunk.copy_(block(L,chunk))
            del L,chunk
        del layers;log('forward '+str(lo),4+(lo-8)//3,12)
    y=x[82*4*4:].reshape(n,16,4,33,5120).transpose(1,2).cpu().numpy()
    prev=np.load(G/'h19.npy',mmap_mode='r').reshape(-1,16,33,5120)
    deviation=max(float(np.max(abs(y[i,0]-prev[j])))for i,j in enumerate(sel))
    print('h19',deviation,flush=True)
    need(deviation<.0005,'h19')
    np.save(d/'h19.npy',y);del y
    effect=(nr[:,:4,1]-nr[:,:4,0])
    match=((effect*v[:,1,None]).sum(-1)/v[:,1].square().sum(-1,keepdim=True))
    e=float(abs(match-labels).max())
    need(e<1e-4,'effect')
    save(d/'check.json',dict(dense=errors,h19=deviation,coefficient=e))
    a=sweep(x[:82*4*4],[r for r in rr[:82*4]for _ in range(4)],group,block,log,off=7)
    np.savez(d/'train.npz',**a)
if __name__=='__main__':launch(sys.argv[-1],run)
