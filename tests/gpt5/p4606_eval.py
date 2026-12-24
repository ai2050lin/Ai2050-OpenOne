"""Evaluate exact saved B19 low-rank updates with higher precision accumulation and matched controls."""
from p4606_train import *
def labels6():
    return [(k,j) for k in steps6()+['XY_mid','YX_mid','scaled']for j in range(2)]
@t.no_grad()
def evaluate(p,d):
    doc,log,ids,x,score,group,block=setup62(p,d)
    src=p['design'];sd=V6/src['seed']/'local';ld=V6/src['train']/'local'
    check(sd/'index.json',src['si']);check(ld/'index.json',src['ti'])
    hist=jsonread(ld/'progress.json');sel,pairs,z,ix,_,far=ids5()
    _,_,bd=design6()
    # Recompute the ERKU pair from input on both adaptive multi-colour replicas.
    ex=ix[64:80];h=x[ex].clone();del x
    m=np.load(SD/'params.npz')
    for lo in range(0,19,3):
        with group(lo,min(19,lo+3))as L:
            for i,l in enumerate(L,lo):
                if i==7:l.mlp.down_proj.weight.add_(cuda(m['V']).T@cuda(m['joint']))
                h=block(l,h)
            del l
        del L;log('input '+str(lo),lo//3+1,30)
    orig=np.load(SD/'plus.npy',mmap_mode='r');rows=np.load(SD/'ix.npz')['rows']
    full=t.cat([cuda(orig[np.searchsorted(rows,ix)]),cuda(np.load(sd/'external.npy')),cuda(orig[np.searchsorted(rows,far)])])
    dev0=float(abs(h-full[64:80]).max())
    plan=jsonread(V6/'panel.json')
    lengths=[len(doc['rows'][i]['ids'])for i in ix]+[len(q)for r in plan['external']for q in r['inputs']]+[len(doc['rows'][i]['ids'])for i in far]
    def count(k):
        if k in ['adapt2','fixed2']:return 1024
        if k in steps6():return 768
        return 512
    total=sum(count(k)for k,j in labels6())
    # Keep B20 batch on host until all projections have been checked.
    y=t.empty((total,33,5120),device='cpu')
    tags=[];ends=[];cursor=0;checkerr={};direct=[];norms={}
    with group(19,20)as L:
        A=cuda(np.load(LD/'a0.npy',mmap_mode='c')).double()
        gram=t.empty((len(full)*33,N*33),device='cuda',dtype=t.double)
        for i in range(0,len(full),16):
            sl=slice(i,i+16);taps=[]
            full[sl]=block(L[0],full[sl],taps=taps)
            a=taps[-1][0].flatten(0,1)
            if i==0:first=a.double()
            gram[i*33:(i+16)*33]=a.double()@A.T
        del taps,a
        backup=L[0].mlp.down_proj.weight.clone()
        for r,(k,j) in enumerate(labels6()):
            label=k+str(j);n=count(k)
            if k=='scaled':
                f='fixed2'+str(j)
                scale=hist['adapt2'+str(j)]['path']/hist[f]['path']
            elif k.endswith('_mid'):f=k[:2]+str(j)+'_mid';scale=1
            else:f=label;scale=1
            D=cuda(np.load(ld/(f+'.npy'))).double()*scale
            w=D.T@A;norms[label]=float(w.norm())
            checkerr[label]=float(((gram[:528]@D).float()-(first@w.T).float()).abs().max())
            if k=='adapt2':
                L[0].mlp.down_proj.weight.copy_(backup+w.float())
                direct.append(block(L[0],h))
            for i in range(0,n,64):
                val=(gram[i*33:(i+64)*33]@D).float().view(64,33,5120)
                y[cursor+i:cursor+i+64]=(full[i:i+64]+val).cpu()
            tags.append((label,n));ends.extend(lengths[:n]);cursor+=n
            del D,w,val
            if r%4==0:log('rebuild '+label,8,30)
        L[0].mlp.down_proj.weight.copy_(backup)
        del backup,first,gram,A,full
    del L,h
    need(max(checkerr.values())<.0005 and cursor==total,'dense')
    direct=t.cat(direct)
    y=y.cuda();log('batch '+str(len(y)),9,30)
    for i in range(20,40):
        with group(i,i+1)as L:
            for h in y.split(16):h.copy_(block(L[0],h))
            direct=t.cat([block(L[0],v) for v in direct.split(16)])
            del h
        del L;log('read '+str(i),i-10,30)
    f=free(score);out=y[t.arange(len(ends),device='cuda'),t.tensor(ends,device='cuda')-1]
    ll=F.linear(f['net'].net.model.norm(out),f['colors'])
    s=t.stack([v.logsumexp(-1)for v in ll.split(list(map(len,p['choices'])),dim=-1)],1).cpu().numpy()
    raw={'full':score(direct,cuda(np.tile(ex,2))).cpu().numpy().reshape(2,16,11)}
    off=0
    for label,n in tags:raw[label]=s[off:off+n];off+=n
    dev=float(abs(raw['full']-np.stack([raw['adapt2'+str(j)][64:80]for j in range(2)])).max())
    ss=np.load(ld/'points.npz');err={}
    for k,j in labels6():
        if k=='scaled':continue
        _,_,sub=split6(j);idx=(np.arange(32)[:,None]*16+tp).ravel()[sub]
        prev=ss[f"{1 if k.endswith('_mid')else 3}_{k.split('_')[0]}{j}_end"][sub]
        err[k+str(j)]=float(abs(prev-raw[k+str(j)][idx]).max())
    np.savez(d/'scores.npz',**raw)
    save(d/'check.json',dict(factor=checkerr,full=dev,h19=dev0,train=err,norm=norms,n=total))
    print('audit',dev,max(err.values()),max(checkerr.values()),flush=True)
    need(np.isfinite(s).all()and dev<.0005 and max(err.values())<.0005,'endpoint')
    log('verified',30,30)
if __name__=='__main__':
    a,b0=sys.argv[1:3];sd=ok6(a);ld=ok6(b0)
    check(sd/'index.json',jsonread(ld.parent/'offline_plan.json')['design']['source'])
    start6(sys.argv[-1],evaluate,seed=a,train=b0,si=sha(sd/'index.json'),ti=sha(ld/'index.json'))
