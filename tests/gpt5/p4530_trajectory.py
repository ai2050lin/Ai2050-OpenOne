"""Post hoc simultaneous inequalities across frozen layers and two word orders."""
import p4524_base
from p4530_base import *
T30=R30/'trajectory'
NAMES30=['h'+str(l)for l in range(34,26,-1)]+['end27','end33','earlyDelta','lateDelta']
def curve30(q,log):
    r,m=samples29();O=panel28(O29);Y=panel28(F30)['y'];E=panel28(X30);M=panel28(M30)
    X=O['response'][:,:,0];owner=O['owner'];six=m['six'][:164]
    V=[X]+list(Y[::-1])+[E[k]for k in NAMES30[8:]]
    need(np.array_equal(owner[::2],owner[1::2]),'orders')
    cases=[];rows=[];pan={}
    for near,mask in enumerate([np.ones_like(X,bool),M['same']&M['gen']]):
        pool=['all','near'][near]
        G=np.full((len(NAMES30),164,3,3),-1.e8)
        for i in range(164):
            p=np.flatnonzero(owner==i);n=np.flatnonzero((owner!=i)&mask[i])
            if not len(n):continue
            need(np.array_equal(n[::2]+1,n[1::2])and np.array_equal(p[::2]+1,p[1::2]),'pronoun')
            d=None
            for j,v in enumerate(V):
                delta=v[i,n,None]-v[i,p]
                d=delta if d is None else np.minimum(d,delta)
                if j==0:continue
                # Both aligned orders, or the strongest condition: every cross-order pair as well.
                aligned=np.minimum(d[::2,::2],d[1::2,1::2])
                every=np.minimum(aligned,np.minimum(d[1::2,::2],d[::2,1::2]))
                for h,z in enumerate([d,aligned,every]):
                    a,b=np.unravel_index(z.argmax(),z.shape)
                    k=1 if h==0 else 2
                    G[j-1,i,h]=[p[b*k],n[a*k],z[a,b]]
        need((G[0,:,0,2]>1.e-7).sum()==[112,69][near],'replay')
        need((np.diff(G[:,:,:,2],axis=0)<=1.e-10).all()and (np.diff(G[:,:,:,2],axis=2)<=1.e-10).all(),'nest')
        for j,name in enumerate(NAMES30):
            for h,mode in enumerate(['any','aligned','every']):
                margin=G[j,:,h,2];ok=margin>-1.e7;flag=margin>1.e-7
                rows.append(dict(pool=pool,last=name,mode=mode,dims=j+2,n=int(ok.sum()),strict=int(flag.sum()),
                          six=int((six&ok).sum()),blockedSix=int((flag&six).sum()),ambiguous=int((abs(margin)<1.e-7).sum())))
                for i in np.flatnonzero(ok):
                    p,t,z=G[j,i,h]
                    cases.append(dict(pool=pool,last=name,mode=mode,code=r[i]['code'],six=bool(six[i]),p=int(p),q=int(t),margin=z,strict=bool(flag[i])))
        pan[pool]=G;log(pool,near+1,2)
    archive20(T30,**pan)
    return dict(limit='Necessary separation condition for coordinatewise nondecreasing functions of these scalar scores only. One record per order pair. Aligned and every require the same physical pair of names. Six is a selected subset. No new validation or intervention.'),cases,rows
if __name__=='__main__':
    stage30(T30,curve30,'Post hoc. Start from x,y34, add y33..27 successively, then four existing extra readouts end27,end33,earlyDelta,lateDelta. All must show >1e-7 larger rival score for one identical witness. Compare arbitrary records, both matched orders on the same names, all four cross-order pairs. No fitting. Include six-answer subset. Do not infer success from absence.',[M30,F30,X30])
