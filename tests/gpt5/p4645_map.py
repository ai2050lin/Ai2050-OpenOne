from p4645_fit import *
@t.no_grad()
def run(doc,layer):
    rows=doc['rows'];tag=s.tag
    ij=np.array(doc['pairs']);pairs=np.stack([ij,ij[:,::-1]],1).reshape(-1,2)
    N=len(rows);idx=np.arange(N);q=np.array([int(not o['train'])for o in rows])
    tr=np.flatnonzero(q[pairs[:,0]]==0);te=np.flatnonzero(q[pairs[:,0]])
    c=idx[q==1];extra=np.full(N,-1,dtype=int);extra[c]=N+np.arange(len(c))
    al=np.array([i for i in c if rows[i][tag]['alias']])
    spec=[o[tag]for o in rows];start=np.array([o['s']for o in spec]);end=np.array([o['e']for o in spec])
    raw=[dict(ids=u['ids'][k])for u,k in zip(spec,q)]+[dict(ids=spec[i]['ids'][0])for i in c]+[dict(ids=spec[i]['alias'][1])for i in al]
    x,last=inp(raw);feat={}
    pos=t.arange(22,device='cuda')
    mask=(pos>=t.tensor(start,device='cuda')[:,None])&(pos<t.tensor(end,device='cuda')[:,None])
    for j in range(layer):
        if j in (0,8,14):
            z=x[:N];feat['h'+str(j)]=(s.pool(z,mask),z[idx,end-1],z[idx,start-1],z[idx,last[:N]])
            del z
        s.fwd(x,j,32)
        if j%2==0:s.log('prefix '+str(j),1+int(30*j/layer))
    x=x.cpu()
    # identical prefix states, projected donor source, and no-op checks
    err=[];prefix=0.
    for a,b in pairs[::2]:
        prefix=max(prefix,float((x[a,:start[a]]-x[b,:start[b]]).abs().max()))
    assert prefix<.002,prefix
    take=np.arange(len(te)//2)[::4]
    mirror=te[np.stack([take*2,take*2+1],1).ravel()]
    np.savez(s.out/'index.npz',pairs=pairs,train=tr,test=te,mirror=mirror,extra=extra,alias=al)
    def forward(ids,ops,name,lo,hi,copy=False,aliases=False):
        src,dst=pairs[ids].T
        l,r=np.repeat(start[src],len(ops)),np.repeat(end[src],len(ops))
        if copy:src,dst=extra[src],extra[dst]
        a,b=np.repeat(src,len(ops)),np.repeat(dst,len(ops))
        op=np.tile(ops,len(ids))
        if aliases:
            pad=np.arange(N+len(c),len(raw))
            a=np.r_[a,pad];b=np.r_[b,pad];op=np.r_[op,np.zeros_like(pad)]
            l=np.r_[l,np.zeros_like(pad)];r=np.r_[r,np.zeros_like(pad)]
        out=[]
        for left in range(0,len(a),5500):
            block=slice(left,left+5500);base=x[a[block]].cuda()
            with s.layers(layer) as ls:
                mod=ls[0];att=mod.self_attn
                for off in range(0,len(base),32):
                    h=base[off:off+32];k=slice(left+off,left+off+len(h))
                    other=x[b[k]].cuda()
                    ll=t.tensor(l[k],device='cuda')[:,None];rr=t.tensor(r[k],device='cuda')[:,None]
                    u=t.tensor(op[k],device='cuda')[:,None];p=pos[None,:]
                    ab=(p>=ll)&(p<rr);question=(p>=rr)&(p<=last[a[k],None])
                    if not off:ref=s.block(mod,h)
                    # 8: negative prefix control. 9: swap full causal suffix at layer entry.
                    h.copy_(t.where((((u==8)&(p<ll))|((u==9)&(p>=ll)))[:,:,None],other,h))
                    z=mod.input_layernorm(other)
                    hooks=[]
                    for proj,bit,where in [(att.k_proj,1,ab),(att.v_proj,2,ab),(att.q_proj,4,question)]:
                        replace=((u<8)&((u&bit)!=0)&where)[:,:,None]
                        v=proj(z)
                        hooks.append(proj.register_forward_hook(lambda m,args,t0,rep=replace,val=v:t.where(rep,val,t0)))
                    try:result=s.block(mod,h)
                    finally:
                        for handle in hooks:handle.remove()
                    if not off:
                        clean=(u[:,0]==0)
                        if clean.any():err.append(float((ref[clean]-result[clean]).abs().max()))
                    h.copy_(result)
            for j in range(layer+1,40):
                s.fwd(base,j,40)
                if (j-layer)%3==1 or j==39:
                    s.log(name+' '+str(left)+' B'+str(j),lo+int((hi-lo)*(left+len(base)*(j-layer)/(39-layer))/len(a)))
            out.append(s.score(base,last[a[block]]).cpu().numpy())
            del h,base
        arr=np.concatenate(out);assert np.isfinite(arr).all()
        if aliases:np.save(s.out/'alias.npy',arr[-len(al):]);arr=arr[:-len(al)]
        return arr.reshape(len(ids),len(ops),11)
    def check(y):
        err.extend([float(abs(y[:,0]-y[:,8]).max()),float(abs(y[np.arange(len(y))^1,0]-y[:,9]).max())])
        assert max(err)<.002,err
    fit=forward(tr,list(range(10)),'fit',31,50);check(fit)
    np.save(s.out/'fit.npy',fit)
    fit45([o['names'][0]for o in rows],feat,idx,pairs,tr,fit);feat.clear()
    lock=read(s.out/'lock.json');assert lock['hash']==sha(s.out/'predictions.npz')
    write(s.out/'opened.json',dict(time=time.time(),lock=sha(s.out/'lock.json')))
    s.log('sealed',53)
    test=forward(te,list(range(10)),'test',54,90,aliases=True);check(test)
    np.save(s.out/'test.npy',test)
    alt=forward(mirror,[0,3,4,7],'mirror',91,99,copy=True)
    np.save(s.out/'mirror.npy',alt)
    old=read(A/'panel.json');orig=read(A/(tag[0]+'map1/index.json'))['test']
    db={old[i]['name']:v for i,v in zip(orig,np.load(A/(tag[0]+'map1/y.npy'))[:,0])}
    diffs=[abs(db[rows[a]['names'][0]]-y0).max() for a,y0 in zip(pairs[te,0],test[:,0]) if rows[a]['names'][0]in db]
    err.append(float(max(diffs)))
    write(s.out/'checks.json',dict(prefix=prefix,layer=layer,errors=err,oldRows=len(diffs)))
    print('validation',prefix,err);assert max(err)<.002
if __name__=='__main__':launch45(run)

