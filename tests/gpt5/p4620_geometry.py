from p4620_base import *
from p4616_roles import prep
src=[0,0,0,1,2,1,1]
def verified(tag):
    d=B/tag
    for k,h in read(d/'done.json').items():assert sha(d/k)==h,k
    assert read(d/'plan.json')['seal']==sha(B/'seal.json')
    return d
def source():
    d=verified('capture1')
    prep(read(J/'rows.json'))
    return [np.load(p,mmap_mode='r')for p in (d/'h19.npy',d/'grad.npy',J/'capture2/h19.npy',J/'capture2/grad.npy')]
def fetch(z,files):
    h,d,hh,dd=files;i=test[z];sl=slice(8*i,8*i+4)
    def get(x):return t.from_numpy(x.copy()).cuda()
    return F.pad(get(h[12*z:12*z+12]),(0,0,0,s.W-h.shape[1])),get(d[z]).flatten(0,1),get(hh[sl]),get(dd[sl])
def gram(x,u,y,v):
    a=x.flatten(0,1)@y.flatten(0,1).T
    d=u.flatten(0,1)@v.flatten(0,1).T
    return (a.double()*d).view(len(x),x.size(1),len(y),y.size(1)).sum((1,3))
@t.no_grad()
def run(rr):
    files=source();ks=[];cross=[];err=[];replay=[];dr=[]
    for f in [B/'solver.md',B/'protocol.md']:print(f,sha(f))
    old=np.load(J/'capture2/kernel.npy')[test,:4,:4]
    with s.layers(19)as ls:
        for z,i in enumerate(test):
            h,d,hh,dd=fetch(z,files);w=d.size(1)
            y,a=s.tapped(ls[0],t.cat([h,hh]))
            q=a[:12,:w].reshape(3,4,w,-1)
            for r in range(4):
                row=rr[12*z+r];b=row['start'];e=row['end']
                assert all(rr[12*z+r+k]['ids'][:e]==row['ids'][:e] for k in [4,8])
                err.append(float(abs(q[:,r,:e]-q[0,r,:e]).max()))
                u=d.view(7,4,w,-1)[:,r]
                p=u[:,b:e].flatten(1).double();m=u[:,e-1].double()
                v=d.view(7,4,w,-1)[:,r^1,rr[12*z+(r^1)]['end']-1].double()
                norm=u.double().flatten(1).norm(dim=1)
                dr.append(dict(norm=norm.tolist(),mass=((p.norm(dim=1)/norm.clamp_min(1e-20))**2).tolist(),cos=(F.normalize(p)@F.normalize(p).T).tolist(),last=(F.normalize(m)@F.normalize(m).T).tolist(),other=(F.normalize(m)@F.normalize(v).T).tolist()))
            x=q[src].flatten(0,1)
            ks.append(gram(x,d,x,d).cpu().numpy())
            cross.append(gram(x,d,a[12:],dd).cpu().numpy())
            replay.append(float(abs(gram(a[12:],dd,a[12:],dd).cpu().numpy()-old[z]).max()))
            if z%5==0:s.log('kernel '+str(i),5+z*18//10)
    print('prefix, kernel',max(err),max(replay))
    np.savez(s.out/'k.npz',K=ks,cross=cross)
    write(s.out/'sensitivity.json',dr);write(s.out/'audit.json',dict(prefix=max(err),kernel=max(replay)))
    assert max(err)<.002 and max(replay)<.002
if __name__=='__main__':start20(run)
