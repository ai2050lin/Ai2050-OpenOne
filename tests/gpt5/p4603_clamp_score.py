from p4603_score import *
def main(tag):
    d=valid63(tag);cfg=jsonread(d.parent/'offline_plan.json')['design']
    check(E/'clamp.md',cfg['clamp']);check(E/'seal.json',cfg['sealed'])
    pairs=material62()['pairs'];Z=np.array([p['new']for p in pairs]);s=np.load(d/'scores.npy').astype(float)
    s[:,:,1]=s[:,:,1][:,:,:,[1,0,3,2],:]
    base=rel(np.load(G/'base.npy').reshape(-1,1,16,11).repeat(2,axis=1)).astype(float)[:,:,receivers]
    m=logmargin(base,Z)
    v=np.array([[J(logmargin(a[:,:,j,:,:],Z)-m)for j in range(4)]for a in s])
    print('free score error',abs(v[:,0]-J(np.load(E/'values.npz')['F'][1:,...,receivers])).max())
    need(np.max(abs(v[:,0]-J(np.load(E/'values.npz')['F'][1:,...,receivers])))<.003,'score')
    p=J(np.load(E/'path1/local/paths.npz')['parts'].astype(float).swapaxes(-1,-2))
    pre=p[1]-p[2]
    y=v[0]-v[1];k=y[0]-y[1];w=y[0]-y[2];both=y[0]-y[3]
    stats={}
    for g in (85,98):
        f=Families(pairs,g)
        def summary(x,hat):
            return dict(contrast=f.test(x),fraction=f.avg(x)/f.avg(y[0]),predicted=f.avg(hat),
                mse=f.avg((hat-x)**2),zero=f.avg(x**2),sign=f.avg(.5+.5*np.sign(x)*np.sign(hat)))
        stats[str(g)]=dict(means=[f.avg(u)for u in y],byArm=[[f.avg(u)for u in z]for z in v],interaction=f.test(both-k-w),
                K=summary(k,pre[:,:,2]),V=summary(w,pre[:,:,3]),KV=summary(both,pre[:,:,2]+pre[:,:,3]),
                primary=holm(dict(V=f.test(w),vsK=f.test(w-k))))
    save(E/'clamp.json',stats);np.save(E/'clamp.npy',v)
    for g,x in stats.items():
        print(g,np.round(x['means'],5),x['primary'])
        for k in ['K','V','KV']:print(k,np.round([x[k][n]for n in ['fraction','predicted','mse','zero','sign']],5))
        print(x['interaction'])
if __name__=='__main__':main(sys.argv[-1])
