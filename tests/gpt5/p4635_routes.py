from p4635_grad import *
@t.no_grad()
def run(doc):
    f=done('test1')
    ix=read(f/'audit.json')['ix'];rr=[doc['rows'][i]for i in ix]
    x,last=inp(rr);del x
    n=t.tensor([o['n']for o in rr],device='cuda');m=mask35(rr)
    x=t.from_numpy(np.load(done('early1')/'hs14.npy',mmap_mode='r')[ix]).cuda()
    d=t.from_numpy(np.load(f/'d.npy',mmap_mode='r')[2].reshape(len(ix),2,11,-1)).cuda()
    # [base,both0,both1,K0,V0,K1,V1]; the last four have independent answer trajectories.
    a=x[:,None].repeat(1,7,1,1)
    for j in range(2):a[:,1+j].add_(restore(d[:,j],n))
    srcK=t.tensor([0,1,2,1,0,2,0],device='cuda')
    srcV=t.tensor([0,1,2,0,1,0,2],device='cuda')
    for j in range(14,40):
        with s.layers(j)as ls:
            l=ls[0]
            for i in range(0,len(rr),5):
                rows=slice(i,i+5);v=a[rows]
                def patch(src):
                    def hook(mod,inp,out):
                        z=out.unflatten(0,(-1,7))
                        return t.where(m[rows,None,:,None],z[:,src],z).flatten(0,1)
                    return hook
                handles=[l.self_attn.k_proj.register_forward_hook(patch(srcK)),l.self_attn.v_proj.register_forward_hook(patch(srcV))]
                try:v.copy_(s.block(l,v.flatten(0,1)).reshape_as(v))
                finally:
                    for hh in handles:hh.remove()
        s.log('route B'+str(j),int((j-13)*3.8))
    y=t.stack([s.score(v,last)[:,:11]for v in a.transpose(0,1)]).cpu().numpy()
    err=float(abs(y[:3]-np.load(f/'y.npy')[[0,5,6]]).max())
    print(err);assert err<.002 and np.isfinite(y).all()
    np.save(s.out/'y.npy',y)
    write(s.out/'audit.json',dict(ix=ix,err=err,arms=['base','GR0','GR1','K0','V0','K1','V1']))
    Y=y[:,:,10].astype(float)-y[:,:,9];b=(Y[1:]-Y[:1]).T
    tot=b[:,:2];K=b[:,2::2];V=b[:,3::2];I=tot-K-V
    u=np.array([o['id']for o in rr])
    ff=np.array([rr[np.where(u==v)[0][0]]['group']for v in sorted(set(u))])
    def agg(x):return cluster(ff,cluster(u,x.mean(1)))
    def rate(a,b):return interval(agg(b*b-a*a),agg(b*b))
    out={}
    for key,fn in [('both',lambda x:x),('mean',lambda x:x.mean(1,keepdims=True)),('diff',lambda x:(x[:,:1]-x[:,1:])*.5)]:
        d,k,v,h=[fn(x) for x in (tot,K,V,I)]
        out[key]=dict(rms=[float(np.sqrt(agg(a*a).mean()))for a in [d,k,v,h]],gain=[rate(d-w,d)for w in [k,v,k+v]],VvsK=rate(d-v,d-k),cross=ci(agg(h)))
    write(s.out/'summary.json',out)
if __name__=='__main__':launch35(run)
