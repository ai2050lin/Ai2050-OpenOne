"""Reload the two shared B19 updates and compare new names, questions and external damage."""
from p4607_train import *
def monitored(j):
    return (16*np.arange(32)[:,None]+tp).ravel()[take7(j)]
@t.no_grad()
def evaluate7(p,d):
    info=p['design'];ld=V7/info['train']/'local';check(ld/'index.json',info['source'])
    doc,log,ids,x,score,group,block=setup62(p,d)
    sel,pairs,z,ix,_,far=ids5()
    ex=ix[64:80];h=x[ex].clone();del x
    m=np.load(SD/'params.npz')
    for lo in range(0,19,3):
        with group(lo,min(19,lo+3))as L:
            for i,l in enumerate(L,lo):
                if i==7:l.mlp.down_proj.weight.add_(cuda(m['V']).T@cuda(m['joint']))
                h=block(l,h)
            del l
        del L;log('ERKU '+str(lo),lo//3+1,40)
    orig=np.load(SD/'plus.npy',mmap_mode='r');rows=np.load(SD/'ix.npz')['rows']
    full=t.cat([cuda(orig[np.searchsorted(rows,ix)]),cuda(np.load(SS/'external.npy'))])
    dev0=float(abs(h-full[64:80]).max())
    lengths=np.array([len(doc['rows'][i]['ids'])for i in ix]+[len(q)for r in jsonread(V6/'panel.json')['external']for q in r['inputs']])
    jobs=jobs7();total=len(jobs)*(352+768)
    y=t.empty((total,33,5120),device='cpu')
    tags=[];ends=[];cursor=0;direct=[];norms={};steps={};num={}
    with group(19,20)as L:
        A=cuda(np.load(LD/'a0.npy',mmap_mode='c')).double()
        gram=t.empty((len(full)*33,N*33),device='cuda',dtype=t.double)
        for i in range(0,len(full),16):
            sl=slice(i,i+16);taps=[]
            full[sl]=block(L[0],full[sl],taps=taps)
            a=taps[-1][0].flatten(0,1)
            if i==64:first=a.double()
            gram[i*33:(i+16)*33]=a.double()@A.T
        del taps,a
        backup=L[0].mlp.down_proj.weight.clone()
        AA=A@A.T
        for r,(k,j,label) in enumerate(jobs):
            check_write(d,2*2**30)
            rc=cuda(rows7(take7(j)));M=AA[rc][:,rc]
            def norm(u):return float(((M@u)*u).sum().sqrt())
            delta=None
            for it in (0,1):
                key=label+str(it)
                u=cuda(np.load(ld/(key+'.npy'))).double()
                steps[key]=norm(u)
                delta=u if not it else delta+u
                indices=np.arange(768) if it else np.setdiff1d(np.arange(512),monitored(j))
                n=len(indices)
                if k=='XY' and it:
                    w=delta.T@A[rc]
                    num[key]=float(abs(first@w.T-gram[64*33:80*33][:,rc]@delta).max())
                    L[0].mlp.down_proj.weight.copy_(backup+w.float())
                    direct.append(block(L[0],h))
                    del w
                for i in range(0,n,32):
                    group_ix=indices[i:i+32];idx=cuda(group_ix)
                    add=gram[cuda(rows7(group_ix))][:,rc]@delta
                    y[cursor+i:cursor+i+32]=(full[idx]+add.float().view(32,33,5120)).cpu()
                tags.append((key,n,indices));ends.extend(lengths[indices]);cursor+=n
            norms[label]=norm(delta);del u,delta,M
            log('project '+label,8+r,40)
        L[0].mlp.down_proj.weight.copy_(backup)
        del backup,first,gram,A,full,AA
    del L,h
    need(max(num.values())<.0005 and cursor==total,'dense')
    direct=t.cat(direct)
    y=y.cuda();log('batch '+str(len(y)),20,40)
    for i in range(20,40):
        with group(i,i+1)as L:
            for h in y.split(16):h.copy_(block(L[0],h))
            direct=t.cat([block(L[0],v)for v in direct.split(16)])
            del h
        del L;log('read '+str(i),i+1,40)
    f=free(score);out=y[t.arange(len(ends),device='cuda'),t.tensor(ends,device='cuda')-1]
    ll=F.linear(f['net'].net.model.norm(out),f['colors'])
    s=t.stack([v.logsumexp(-1)for v in ll.split(list(map(len,p['choices'])),dim=-1)],1).cpu().numpy()
    raw={'full':score(direct,cuda(np.tile(ex,2))).cpu().numpy().reshape(2,16,11)}
    off=0;trace=np.load(ld/'trace.npz');err={};flip={}
    for key,n,indices in tags:
        buf=np.empty((512 if n==352 else 768,11),dtype='f');buf[indices]=s[off:off+n];off+=n
        sub=monitored(int(key[-2]));before=trace[key+'_end']
        if n==352:buf[sub]=before
        else:
            err[key]=float(abs(before-buf[sub]).max())
            flip[key]=int((before.argmax(1)!=buf[sub].argmax(1)).sum())
        raw[key]=buf
    dev=float(abs(raw['full']-np.stack([raw['XY'+str(j)+'1'][64:80]for j in range(2)])).max())
    np.savez(d/'scores.npz',**raw)
    save(d/'check.json',dict(factor=num,full=dev,h19=dev0,train=err,flip=flip,norm=norms,step=steps,n=total))
    print('audit',dev,max(err.values()),max(num.values()),sum(flip.values()),flush=True)
    need(np.isfinite(s).all()and dev<.0005 and max(err.values())<.0005 and sum(flip.values())==0,'endpoint')
if __name__=='__main__':
    tag=sys.argv[1];ld=ok7(tag)
    launch7(sys.argv[2],evaluate7,train=tag,source=sha(ld/'index.json'))
