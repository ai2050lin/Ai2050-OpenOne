from p4642_forecast import *
@t.no_grad()
def run(rr):
    tr=np.array([j for j,o in enumerate(rr) if o['train']]);te=np.array([j for j,o in enumerate(rr) if not o['train']])
    swap=np.array([j for j in te if rr[j|1]['two']])
    raw,mask=design(rr);other,sm=design([rr[j]for j in swap],True)
    assert all(not {rr[i][k]for i in tr}&{rr[i][k]for i in te}for k in ['group','genus','name','id'])
    x,last=inp(raw+other);n=len(rr);feat={}
    m=t.cat([mask,sm]);idx=t.arange(n,device='cuda');ends=(m[:n,1]==1).int().argmax(1)
    for j in range(28):
        if j in (0,8,14,20):
            u=x[:n]
            feat['h'+str(j)]=t.stack([s.pool(u,m[:n,1]!=0),u[idx,ends],u[idx,last[:n]],s.pool(u,m[:n,3]>0),s.pool(u,m[:n,3]<0)],1).cpu().numpy()
            del u
        s.fwd(x,j,32);s.log('prefix B'+str(j),2+j)
    # offload immutable input so large batches need only one state bank
    x=x.cpu();norms=[];errors=[]
    def forward(ii,start,size):
        a=x[ii].cuda().repeat_interleave(5,0);z=m[ii].flatten(0,1)
        with s.layers(28)as ls:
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
        for j in range(29,40):
            s.fwd(a,j,40);s.log('late B'+str(j),start+int((j-28)*size/11))
        y=s.score(a,last[ii].repeat_interleave(5)).reshape(len(ii),5,11)
        assert y.isfinite().all()
        return y.cpu().numpy()
    fit=forward(tr,30,15)
    np.save(s.out/'fit.npy',fit)
    train42(rr,feat,fit,tr);feat.clear()
    lock=read(s.out/'lock.json');assert lock['hash']==sha(s.out/'forecast.npz')
    opened=time.time();assert opened>lock['time']
    write(s.out/'opened.json',dict(time=opened,lock=sha(s.out/'lock.json')))
    y=forward(te,47,29);np.save(s.out/'y.npy',y)
    d=forward(n+np.arange(len(swap)),77,21);np.save(s.out/'swap.npy',d)
    check={}
    if s.tag=='qwen':
        real=np.array([rr[j]['index']for j in te])
        lut={k:i for i,k in enumerate(read(Z/'opposite1/audit.json')['ix'])}
        ref=np.load(Z/'opposite1/y.npy')[:2,[lut[k]for k in real]].transpose(1,0,2)
        check['past']=float(abs(ref-y[:,:2]).max())
    write(s.out/'index.json',dict(train=tr.tolist(),test=te.tolist(),swap=swap.tolist(),control=errors,check=check))
    assert max(check.values(),default=0.)<.002 and max(errors)<.002,(check,errors)
if __name__=='__main__':launch42(run)
