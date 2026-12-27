"""Post-hoc controls, no tuning. Both directions within the same slot order."""
from p4679_metrics import *
for tag in sys.argv[1:] or models:
    d=B/tag[0]
    z=np.load(d/'scores.npy')[:n].astype(float)
    a=np.load(d/'arms.npz')
    f=np.load(B/f'{tag}_hs0_no_constant.npy')
    p=np.load(d/'forecast20.npz')['joint']
    ok=z.argmax(1)==truth
    v=individual(a['d2']-z)
    err=individual(f[:,78:89]-f[:,56:67])-v
    den=(v*v).sum(1)
    count={}
    for label,m in [('real',groups<24),('material',groups>=24)]:
        r={}
        r['zero_no_constant']=stat(den-(err*err).sum(1),m,den)
        r['zero_winner']=stat(f[:,56:67].argmax(-1)==z.argmax(-1),m)
        first=np.arange(5)
        Z=np.stack([a['d'+str(k)] for k in range(-4,5)],1)
        loc=4+first[None]*np.where(p[:,0:1]>0,1,-1)
        hit=Z[ix[:,None],loc].argmax(-1)==other[:,None]
        pred=p[:,12:].reshape(n,9,11)[ix[:,None],loc].argmax(-1)
        req=p[:,1:12].argmax(1)
        actual=np.where(hit.any(1),hit.argmax(1),5)
        q=pred==req[:,None]
        est=np.where(q.any(1),q.argmax(1),5)
        for name,mask in [('verb',ix%8<4),('ordinal',ix%8>=4),('all',ix>=0)]:
            h=mask&m&diff&ok
            reach=h&(actual<5)
            u=reach&(req==other)
            good=h&ok[alt]&(inn==0)
            wrong=mask&m&diff&~ok
            select=ix//2%2
            r[name]=dict(bothCorrect=int(good.sum()),total=int((mask&m&diff).sum()//2),
                byOrder=[int((h&(select==j)).sum()) for j in range(2)],
                oppositeMiss=int((wrong&(z.argmax(1)==other)).sum()),thirdMiss=int((wrong&(z.argmax(1)!=other)).sum()),
                reachable=int(reach.sum()),matched=int((reach&(est==actual)).sum()),
                correctTargetAndReach=int(u.sum()),matchedAndCorrect=int((u&(est==actual)).sum()),
                preexistingWrongSign=int((h&((p[:,0]>0)!=(inn==0))).sum()))
        count[label]=r
    write(B/f'{tag}_sensitivity.json',count)
    print(tag,count)
