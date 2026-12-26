from p4642_forecast import *
def locate(rr,x,last,m,tr):
    import hashlib
    g=np.array([rr[j]['group']for j in tr])
    sl=np.array([i for fam in sorted(set(g)) for i in sorted([k for k in tr if rr[k]['group']==fam],key=lambda k:hashlib.sha256(rr[k]['id'].encode()).digest())[:6]])
    f=np.array([rr[i]['group']for i in sl]);v=x[sl];hist=[]
    for j in range(20,40):
        hist.append(v.cpu());s.fwd(v,j,32)
        if j%4==0:s.log('select B'+str(j),22+j-20)
    slopes=[]
    with t.enable_grad():
        z=v.requires_grad_();y=s.score(z,last[sl]);a=y.topk(2,1).values
        grad=t.autograd.grad((a[:,0]-a[:,1]).sum(),z)[0]
        for j in range(39,19,-1):
            v=hist.pop().cuda();parts=[]
            with s.layers(j)as ls:
                l=ls[0]
                for i in range(0,len(sl),24):
                    h=slice(i,i+24);q=v[h].detach().requires_grad_();tape=[]
                    handle=l.self_attn.v_proj.register_forward_hook(lambda mod,args,u:tape.append(u))
                    try:u=s.block(l,q)
                    finally:handle.remove()
                    gx,gv=t.autograd.grad(u,[q,tape[0]],grad[h])
                    parts.append((((gv*tape[0].detach()).sum(-1))[:,None,:]*m[sl[h],1:]*.75).sum(2).cpu().numpy())
                    grad[h]=gx
            slopes.append(np.concatenate(parts))
            if j%4==0:s.log('select backward '+str(j),40+(40-j)//2)
    val=np.stack(slopes[::-1],1);a=cluster(f,abs(val)).mean((0,2));pick=int(20+np.argmax(a))
    np.save(s.out/'derivatives.npy',val)
    write(s.out/'choice.json',dict(time=time.time(),sl=sl.tolist(),sensitivity=a.tolist(),pick=pick,protocol=sha(A/'extra.md')))
    print('selected',pick,a)
    return pick

@t.no_grad()
def run(rr):
    assert s.tag=='glm'
    info=read(valid42('gmap1')/'index.json')
    te=np.array(info['test']);tr=np.array(info['train'])
    raw,m=design(rr);x,last=inp(raw);n=len(x);feat={}
    idx=t.arange(n,device='cuda');ends=(m[:,1]==1).int().argmax(1)
    for j in range(21):
        if j in (0,8,14,20):
            feat['h'+str(j)]=t.stack([s.pool(x,m[:,1]!=0),x[idx,ends],x[idx,last],s.pool(x,m[:,3]>0),s.pool(x,m[:,3]<0)],1).cpu().numpy()
        if j<20:s.fwd(x,j,32);s.log('prefix B'+str(j),2+j)
    pick=locate(rr,x,last,m,tr)
    if pick==28:return
    for j in range(20,pick):
        s.fwd(x,j,32);s.log('select forward '+str(j),50+(j-20)//2)
    # offload immutable input so large batches need only one state bank
    x=x.cpu();norms=[];errors=[]
    def forward(ii,start,size):
        a=x[ii].cuda().repeat_interleave(5,0);z=m[ii].flatten(0,1)
        with s.layers(pick)as ls:
            l=ls[0]
            for i in range(0,len(a),35):
                h=slice(i,i+35)
                def hook(mod,args,v):
                    if i==0:
                        norms.append(v.reshape(-1,5,22,v.shape[-1]).norm(dim=3)[:,0].cpu().numpy())
                    return v*(1+.75*z[h,:,None])
                if i==0:ref=s.block(l,a[h][::5])
                handle=l.self_attn.v_proj.register_forward_hook(hook)
                try:a[h]=s.block(l,a[h])
                finally:handle.remove()
                if i==0:errors.append(float(abs(ref-a[h][::5]).max()))
        s.log('V '+str(len(ii)),start)
        for j in range(pick+1,40):
            s.fwd(a,j,40);s.log('late B'+str(j),start+int((j-pick)*size/max(1,39-pick)))
        y=s.score(a,last[ii].repeat_interleave(5)).reshape(len(ii),5,11)
        assert y.isfinite().all()
        return y.cpu().numpy()
    fit=forward(tr,60,13)
    np.save(s.out/'fit.npy',fit)
    train42(rr,feat,fit,tr);feat.clear()
    lock=read(s.out/'lock.json');assert lock['hash']==sha(s.out/'forecast.npz')
    opened=time.time();assert opened>lock['time']
    write(s.out/'opened.json',dict(time=opened,lock=sha(s.out/'lock.json')))
    y=forward(te,75,24);np.save(s.out/'y.npy',y)
    check=float(abs(y[:,0]-np.load(A/'gmap1/y.npy')[:,0]).max())
    write(s.out/'index.json',dict(train=tr.tolist(),test=te.tolist(),control=errors,check=check))
    assert max([check]+errors)<.002,(check,errors)
if __name__=='__main__':launch42(run)
