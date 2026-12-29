"""Secondary checks, specified after launch. Conditional on the measured attention states."""
from p4712_score import *
def diag(tag):
    f=R/tag[0]; y=np.load(f/'test.npz');a=np.load(f/'arms.npz')
    pref=np.load(f/'single.npy').reshape(TRAIN+TEST,3,2,11)[TRAIN:,:,0].argmax(-1)
    u,v,w=pref.T
    j=np.arange(TEST);ok=u!=w
    sel=np.where((np.arange(N)&4)>0)[0]
    t=y['B'][sel].astype(float)
    def mscore(x):
        q=x.reshape(TEST,-1,11)
        return (q[j,:,u]-q[j,:,w]).reshape(TEST,2,2,2,2)[:,:,:,:,0].mean(1)
    m,ms=map(mscore,[t,a['swapB'].astype(float)])
    def flip(z):return z[:,0]-z[:,1]
    result=dict(native=[ci(q[ok])for q in flip(m).T],swapped=[ci(q[ok])for q in flip(ms).T],
                half=[ci(q[ok]) for q in ((flip(m)-flip(ms))*.5).T])
    def r(k):
        if k=='native': return cen(y['route'][sel].astype(float))
        return cen(a[k+'H'].astype(float)-a[k+'V'].astype(float))
    obs=r('native');du=r('swap')-obs
    qry=r('clamp')-obs
    def accum(z):return z.reshape(TEST,-1).sum(1)
    def proj(u0,v0):return ci(accum(u0*v0),accum(v0*v0))
    result.update(clamp=proj(qry,du),readCue=proj(du,obs[np.arange(len(sel))^4]-obs),
                  reverse=proj(du,obs),swapScale=ci(sq(du),sq(obs)),cue14=proj(r('from14')-obs,du))
    result['DID_by_position']={}
    for shift in [0,1]:
        winner=t.reshape(TEST,2,2,2,2,11)[ok,shift,0,1,0].argmax(-1)
        result['DID_by_position'][shift]=[int((winner==q[ok]).sum())for q in [u,w]]
    # Compare the four blocks of repeated labels in the holdout, family by family.
    result['families']=[]
    for i in range(4):
        selg=(j%4==i)&ok
        win=t.reshape(TEST,2,2,2,2,11)[selg,:,0,1,0].argmax(-1)
        result['families'].append([int((win==q[selg,None]).sum())for q in [u,w]]+[win.size])
    write(R/f'{tag}_diagnostics.json',result)
    print(tag,result)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:diag(tag)
