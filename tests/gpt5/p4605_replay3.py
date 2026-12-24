from p4605_learn import *
@t.no_grad()
def replay(p,d):
    doc,log,ids,x,score,group,block=setup62(p,d)
    info=p['design'];sd,ld=[U/k/'local'for k in info['tags']]
    for src,h in zip([sd,ld],info['refs']):check(src/'index.json',h)
    sel,pairs,z,ix,_,far=ids5()
    # Full recomputation of both directions for the prechosen example from raw input IDs.
    ix0=ix[64:80];full=x[ix0].clone();del x
    params=np.load(sd/'params.npz')
    cd=lambda x:t.from_numpy(x).cuda()
    for lo in range(0,19,3):
        with group(lo,min(lo+3,19))as L:
            for i,l in enumerate(L,lo):
                if i==7:
                    delta=cd(params['V']).T@cd(params['joint'])
                    l.mlp.down_proj.weight.add_(delta);del delta
                full=block(l,full)
            del l
        del L;log('input '+str(lo),lo//3+1,31)
    st=states(sd,ix)
    stored=cd(st[0][64:80]);err=float(abs(stored-full).max())
    print('hs19 full',err,flush=True)
    # Full and cached routes use different FP32 reduction orders. Both scored at the endpoint.
    del stored
    rows=np.load(sd/'ix.npz')['rows']
    st[0]=np.concatenate([st[0],np.load(sd/'plus.npy',mmap_mode='r')[np.searchsorted(rows,far)]])
    inds=[];labels=[];cursor=0
    def pieces():
        for m,label in enumerate(['right0','wrong0','none0']):
            yield label,m,None,None
        for k,n in methods:
            for j in range(2):yield name(k,n,j),pos(k),n,j
    size=sum(768 if not m and n in (None,8)else 512 for label,m,n,j in pieces())
    y=t.empty((size,33,5120),device='cpu')
    checkerr=[];den=[];oldfp=[];cast=[]
    with group(19,20)as L:
        dense=[]
        for label,m,n,j in pieces():
            far0=m==0 and n in (None,8)
            take=np.r_[ix,far] if far0 else ix
            a=np.load(ld/f'a{m}.npy',mmap_mode='c')
            if n:
                D=cd(np.load(ld/(label+'.npy')))
                A=cd(a)
                wd=D.double().T@A.double()
                den.append(float(wd.norm()))
                w=wd.float()
                if n==8:dense.append(w.clone())
            for i in range(0,len(take),16):
                h=cd(st[m][i:i+16]);taps=[]
                val=block(L[0],h,taps=taps)
                if n:
                    u=taps[-1][0];du=(u.double()@wd.T).float();val+=du
                    if i==0:
                        oldfp.append(float(((u@A.T)@D-u@(D.T@A).T).abs().max()))
                        ff=((u.double()@A.T.double())@D.double()).float()
                        checkerr.append(float((ff-du).abs().max()))
                        cast.append(float((u@w.T-du).abs().max()))
                        print(label,oldfp[-1],checkerr[-1],cast[-1],flush=True)
                        del ff
                y[cursor:cursor+16]=val;cursor+=16
            if n:del D,A,w,u,wd,du
            inds.extend(take.tolist());labels.append([label,len(take)])
            del h,taps,val
        del st
        orig=L[0].mlp.down_proj.weight.clone()
        hlist=[]
        for w in dense:
            L[0].mlp.down_proj.weight.copy_(orig+w)
            hlist.append(block(L[0],full))
        L[0].mlp.down_proj.weight.copy_(orig)
        full=t.cat(hlist)
        del hlist,w,dense,orig
    del L
    save(d/'factor.json',dict(cursor=cursor,size=size,original=oldfp,acc64=checkerr,cast=cast))
    need(cursor==size and max(checkerr)<.0005,'factor')
    y=y.cuda()
    log('dense',8,31)
    for i in range(20,40):
        with group(i,i+1)as L:
            for v in y.split(16):v.copy_(block(L[0],v))
            full=t.cat([block(L[0],h) for h in full.split(16)])
            del v
        del L;log('read '+str(i),i-11,31)
    s=score(y,t.tensor(inds,device='cuda')).cpu().numpy()
    q=score(full,t.tensor(np.tile(ix0,2),device='cuda')).cpu().numpy().reshape(2,16,11)
    r={};cursor=0
    for label,m in labels:
        r[label]=s[cursor:cursor+m].reshape(-1,16,11);cursor+=m
    diff=float(abs(r['none0'].reshape(-1,11)-np.load(G/'base.npy')[ix]).max())
    dev=float(abs(q-np.stack([r[name('joint',8,i)][4] for i in range(2)])).max())
    print('check',diff,dev,max(checkerr),flush=True)
    np.savez(d/'scores.npz',**r,full=q)
    save(d/'check.json',dict(hs19=err,dense=max(checkerr),norms=den,base=diff,endpoint=dev,labels=labels,total=size))
    need(np.isfinite(s).all()and diff<.0005 and dev<.0005,'replay')
    log('done',31,31)
if __name__=='__main__':
    tags=sys.argv[1:3]
    refs=[sha(ok5(k)/'index.json') for k in tags]
    check(U/tags[0]/'local/index.json',jsonread(U/tags[1]/'offline_plan.json')['design']['source'])
    launch5(sys.argv[-1],replay,tags=tags,refs=refs)
