"""Additional shared dose grid with calibration on training prompts only."""
from p4607_eval import *
grid=[.6,1.2,1.8,3.,3.6,4.2,4.8,5.4,6.,7.2]
def candidate(a,b):
    low=min(sum(a),sum(b))
    return low,abs(sum(a)-sum(b)),max(abs(i-j) for i,j in zip(a,b))
def matchable(a,b):
    low,delta,worst=candidate(a,b)
    return delta<=3 and worst<=3
def requested(d):
    tr=np.load(d/'trace.npz');z=ids5()[2]
    out=[]
    for a,b0 in [('XY','YX'),('UV','VU')]:
        x,y=[[int((tr[k+str(j)+'1_end'][:32].argmax(-1)==z).sum())for j in (0,1)]for k in [a,b0]]
        if not matchable(x,y)or min(sum(x),sum(y))<32:out.append([a,b0])
    return out
def pick(count):
    slots=[]
    for i,(a,b0) in enumerate(count):
        if matchable(a,b0):
            low,diff,_=candidate(a,b0);slots.append((-low,diff,i))
    return min(slots)[2]if slots else None
@t.no_grad()
def matched(p,d):
    spec=p['design'];ld=V7/spec['train']/'local'
    check(ld/'index.json',spec['source']);check(V7/'match.md',spec['rule'])
    doc,log,ids,x,score,group,block=setup62(p,d);del x
    X=requested(ld);assert X==spec['sets']
    sel,pairs,z,ix,_,_=ids5()
    h=cuda(np.load(SS/'hs20.npy'))
    A=cuda(np.load(LD/'a0.npy',mmap_mode='c')).double()
    v=[];ix0=[];labels=[]
    def read(k,j):
        return [cuda(np.load(ld/(k+str(j)+str(i)+'.npy'))).double()for i in range(2)]
    gram=A@A.T
    for a,b0 in X:
        for k in [a,b0]:
            for j in range(2):
                sub=take7(j);T=sub[:32];rc=cuda(rows7(sub))
                u0,u1=read(k,j)
                m=gram[cuda(rows7(T))][:,rc]
                w=m@u0;r=m@u1
                for length in grid:
                    v.append(h[cuda(T)]+(w+r*(length/2.4)).float().view(32,33,5120))
                    ix0.extend(design6()[0][T])
                labels.append(k+str(j))
    del A,gram,u0,u1,m,w,r,h
    q=small7(t.cat(v),np.array(ix0),score,group,block,log,0,22).reshape(len(X),2,2,len(grid),32,11)
    del v
    counts=(q.argmax(-1)==z).sum(-1).transpose(0,3,1,2).tolist()
    slots=[pick(v) for v in counts]
    np.save(d/'teacher.npy',q)
    save(d/'selected.json',dict(lengths=grid,sets=X,counts=counts,slots=slots,hash=sha(d/'teacher.npy'),time=time.time()))
    print('calibration',counts,slots)
    log('selected',6,22)
    if all(i is None for i in slots):
        log('unmatched',22,22);return
    orig=np.load(SD/'plus.npy',mmap_mode='r');rows=np.load(SD/'ix.npz')['rows']
    full=cuda(orig[np.searchsorted(rows,ix)])
    A=cuda(np.load(LD/'a0.npy',mmap_mode='c')).double()
    gram=t.empty((len(full)*33,N*33),device='cuda',dtype=t.double)
    with group(19,20)as L:
        for i in range(0,len(full),16):
            sl=slice(i,i+16);taps=[]
            full[sl]=block(L[0],full[sl],taps=taps)
            gram[i*33:(i+16)*33]=taps[-1][0].flatten(0,1).double()@A.T
        del taps
    del A,L
    y=[];labels=[];r0=[]
    for a,slot in enumerate(slots):
        if slot is None:continue
        for i,k in enumerate(X[a]):
            for j in range(2):
                rc=cuda(rows7(take7(j)));u0,u1=read(k,j)
                inc=u0+u1*(grid[slot]/2.4)
                z0=t.empty_like(full)
                for h0 in range(0,len(full),32):
                    sl=slice(h0,h0+32)
                    gg=gram[h0*33:(h0+32)*33][:,rc]
                    z0[sl]=full[sl]+(gg@inc).float().view(32,33,-1)
                y.append(z0);labels.append(k+str(j));r0.append(q[a,i,j,slot])
                log('reload '+labels[-1],6+len(labels),22)
    del gram,full,u0,u1,z0,inc,gg
    y=t.cat(y);idx=cuda(np.tile(ix,len(labels)))
    for lo in range(20,40,4):
        with group(lo,lo+4)as L:
            for a in y.split(16):
                for l in L:a.copy_(block(l,a))
            del a,l
        del L;log('holdout '+str(lo),15+(lo-20)//4,22)
    s=score(y,idx).cpu().numpy().reshape(len(labels),512,11)
    dev=max(float(abs(v[monitored(int(k[-1]))[:32]]-r).max())for k,v,r in zip(labels,s,r0))
    flip=sum(int((v[monitored(int(k[-1]))[:32]].argmax(-1)!=r.argmax(-1)).sum()) for k,v,r in zip(labels,s,r0))
    np.savez(d/'scores.npz',**dict(zip(labels,s)))
    save(d/'check.json',dict(maxerr=dev,flip=flip))
    need(dev<.0005 and not flip,'teacher')
    log('done',22,22)
if __name__=='__main__':
    tag=sys.argv[1];ld=ok7(tag);X=requested(ld)
    if X:launch7(sys.argv[2],matched,train=tag,source=sha(ld/'index.json'),sets=X,rule=sha(V7/'match.md'))
    else:print('Both splits already matched')
