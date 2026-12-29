"""Post hoc cross-form challenge. Fixed predictions only, no regression or refitting."""
from p4720_score import *
def assess(y,h,l,r,gen):
    results={}
    for j,name in enumerate(['latin','alias']):
        target=y[:,:,j:j+1]
        def paired(a):return np.concatenate([a[:,:,:,l],a[:,:,:,r]],axis=3)
        gp=np.tile(gen[l],2)
        same=cluster_error(target,h[:,:,j:j+1],gen)
        cross=h[:,:,1-j:2-j]
        transfer=cluster_error(target,cross,gen)
        m=cluster_error(paired(target),paired(cross),gp)
        w=cluster_error(paired(target),np.roll(paired(cross),len(l),axis=3),gp)
        results[name]=dict(same=ci(same),cross=ci(transfer),crossMatched=ci(m),crossWrong=ci(w),adv=ci(m-w))
    return results
def full():
    res={}
    for tag in MODELS:
        val=np.load(verified(tag,'validate')/'test.npz')
        f=np.load(R/f'{tag}_pred.npz')
        res[tag]=assess(dc_fold(pruned(val,80),f['fold']),dc_fold(f['plant14'],f['fold']),u,v,g)
    m=read(R/'transfer/roster.json');n=[p['obj']for p in m['plants']]
    x=R/'transfer/test/l'
    y=within(pruned(np.load(x/'test.npz'),0));h=within(np.load(x/'forecast.npz')['pred14'])
    l,r=np.array([[n.index(i)for i in e['ab']]for e in m['edges']]).T
    gen=np.array([p['genus']for p in m['plants']])
    res['held']=assess(y,h,l,r,gen)
    check=read(R/'transfer/result.json')['scores']
    assert abs(cluster_error(y,h,gen)[0]-check['pred14'][0])<1.e-7
    write(R/'crossname.json',res)
    for t0 in ['llama','held']:print(t0,res[t0])
if __name__=='__main__':full()
