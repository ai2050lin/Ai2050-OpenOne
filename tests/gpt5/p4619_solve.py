from p4619_predict import *
import time
def verified19(tag):
    d=N/tag
    for k,h in read(d/'done.json').items():assert sha(d/k)==h
    assert read(d/'plan.json')['seal']==sha(N/'seal.json')
    return d
def solve():
    check_write(N,1<<24)
    assert not (N/'solver.json').exists()
    d=verified19('probe1');y=np.load(d/'probe.npy').astype(float)
    base=y[:,:,0];slope=(y[:,:,1:3]-y[:,:,3:])/.8
    stat=read(d/'metric.json')['stats']
    uv=np.mgrid[-80:81,-80:81].reshape(2,-1).T/40
    radius=np.linalg.norm(uv,axis=1)
    opt=[];estimate=[];norm=[]
    for label,cap in [('two',1),('eleven',1),('eleven2',2)]:
        co=[];est=[];length=[]
        for z,i in enumerate(test):
            for r in range(2):
                yy=base[z,r]+np.einsum('nd,djk->njk',uv,slope[z,r])
                ix=[g[i]]if label=='two'else [k for k in range(11)if k!=new[i]]
                margin=(yy[:,:,new[i],None]-yy[:,:,ix]).min((1,2))
                score=np.where(radius<=cap+1e-12,np.minimum(1,margin)-radius*1e-9,-np.inf)
                ix=score.argmax();vec=uv[ix]
                co.append(vec@stat[2*z+r]['white']);est.append(yy[ix]);length.append(radius[ix])
        print(label,np.mean(length),np.sum((np.array(est).reshape(-1,2,2,11).argmax(-1)==new[test,None,None]).all(-1)))
        opt.append(np.reshape(co,(-1,2,2)));estimate.append(np.reshape(est,(-1,2,2,11)));norm.append(np.reshape(length,(-1,2)))
    np.savez(N/'solver.npz',coef=opt,pred=estimate,radius=norm,slope=slope)
    write(N/'solver.json',dict(time=time.strftime('%F %T'),files={str(p.relative_to(ROOT)):sha(p) for p in [N/'solver.npz',N/'lock.json',Path(__file__),d/'done.json']}))
if __name__=='__main__':solve()
