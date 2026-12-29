"""Temporal, scale and matched transfer controls on the fixed GLM panel."""
from p4710_causal import *
def keyscore():
    folder=R/'glm_k'
    old.verify(R/'supplement.json')
    assert read(folder/'plan.json')['seal']==sha(R/'supplement.json')
    for k,v in read(folder/'done.json').items():assert sha(folder/k)==v
    u=np.load(folder/'controls.npz')
    sel=u['sel']
    assert (sel==np.where(np.arange(576)%8<2)[0]).all()
    p=np.array(read(R/'glm_causal.json')['pref'])[sel];idx=np.arange(144)
    valid=p[::4]!=p[1::4]
    def m(q):return q[idx,p]-q[idx,p[idx^1]]
    def stats(x,other):
        if not other:return ci(x[valid])
        return ci((x*valid).reshape(2,18).sum(0),valid.reshape(2,18).sum(0))
    def gap(q):return (m(u[q+'H'])-m(u[q+'V'])).reshape(36,2,2).astype(float).mean(2)
    orig=gap('0')
    out={}
    for k in [str(i)for i in range(8)]+['angle','scale','noise','other']:
        other=k=='other';a,b=gap(k).T
        changed=(u[k+'B'].argmax(-1)!=u['0B'].argmax(-1))
        out[k]=dict(A=stats(a,other),O=stats(b,other),delta=stats(b-a,other),drop=stats(orig[:,1]-orig[:,0]-b+a,other),
            flip=int(changed.sum()),flipValid=int(changed.reshape(36,4)[valid].sum()),
            rms=float(np.sqrt(.2*np.sum(center(u[k+'B']-u['0B'])**2)/len(sel))))
        keep=valid&(~changed.reshape(36,4).any(1))
        out[k]['unchangedN']=int(keep.sum())
        out[k]['unchangedDelta']=float((b-a)[keep].mean())
        out[k]['byFam']=[float((b-a)[valid&(np.arange(36)%3==j)].mean())for j in range(3)]
        out[k]['oppositeCount']=int(((b-a)[valid]<0).sum())
        print(k,*np.round(out[k]['delta'],3),changed.sum())
    for k,j in zip(['1','2','4'],['6','5','3']):
        out[k]['loss']=stats((gap(j)-gap('7'))@np.array([-1,1]),False)
    ref=read(R/'glm_causal.json')['transfer']
    for k,j in [('0','base'),('7','cueK')]:
        assert max(abs(np.array(out[k]['delta'])-ref[j]['remaining']))<.005
    tr=u['trace'].astype(float)
    for lo,hi in [(14,20),(20,26),(26,40)]:
        a=tr[lo-14:hi-14].sum((0,1))
        out['B'+str(lo)]=dict(radialRatio=a[3]/a[0],matchedCos=a[5]/np.sqrt(a[0]*a[4]))
    write(R/'keyscore.json',out)
if __name__=='__main__':keyscore()
