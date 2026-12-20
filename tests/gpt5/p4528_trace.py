"""P4528: unit-state trajectories on fixed target, original rival, new rival. Offline."""
import p4524_base
from p4528_base import *
POSITIONS28=[0,2,3]
def rows28(D):
    meta=meta28();out=[]
    for t,idx,extra in cohorts28():
        a=D[t+'_base'];lost=D[t+'_lost'];w=D[t+'_worst'];add=D[t+'_add'];prev=D[t+'_old']
        for j in np.flatnonzero(a):
            for k in range(4):
                o,d=divmod(k,2);i=idx[j]
                out.append(dict(roster=t,idx=i,code=meta[i]['code'],lost=lost[j],primary=w[j]==k,
                     order=o,side=d,old=prev[j,k],new=add[j,k],view=k))
    return out
def reader28():
    a,z,ix,_,_,_,te=data21()
    earlier=ix[te][:,:,[2,4]].ravel()
    tr=panel28(P26)['train'];held=panel28(P26)['test']
    def states(l,use):
        # use flattened row IDs in E27 order, plus final training block, batch all positions in one disk pass.
        name=f'hs{l}.npy'
        A=np.load(D27/name,mmap_mode='r').reshape(895,4,4,5120)
        V=np.load(D25/name,mmap_mode='r').reshape(583,4,4,5120)
        old=slice26(a,earlier,l).reshape(453,4,4,5120)
        out=np.empty((len(use),4,4,5120),np.uint16)
        for left,right,field,lookup in [(0,895,A,np.arange(895)),(895,1323,V,held),(1323,1776,old,np.arange(453)),(1776,1931,V,tr)]:
            ok=(use>=left)&(use<right)
            out[ok]=field[lookup[use[ok]-left]]
        return out
    return states
def trace28(q,log):
    D=panel28(D28);C=panel28(F28)['centered'];entries=rows28(D);beta=coeff28()[len(LEX27):]
    extract=lambda k:np.array([v[k]for v in entries])
    t=extract('idx');o=extract('order');d=extract('side');primary=extract('primary');lost=extract('lost');j=extract('old');k=extract('new')
    use=np.unique(np.r_[t,j,k,np.arange(1776,1931)])
    id0=np.searchsorted(use,t);id1=np.searchsorted(use,j);id2=np.searchsorted(use,k)
    qa=2*d+(o^d);kb=3-qa
    need(np.array_equal(use[-155:],np.arange(1776,1931)),'calibration')
    get=reader28()
    # Margin trajectory axes: layer, site, query, rival (previous/added), statistic.
    ledger=np.zeros((41,3,len(t),2,5))
    prev={};coords=np.zeros((5,primary.sum(),5120));errors=[]
    for l in range(41):
        raw=get(l,use)
        for site,p in enumerate(POSITIONS28):
            train=unit23(B17(raw[-155:,:,p]).astype(float)).mean(0)
            def unit(which,view):return unit23(B17(raw[which,view,p]).astype(float))
            Q=unit(id0,qa)-train[qa]
            T=unit(id0,kb)
            prevQ=prev.get((p,'q'),np.zeros_like(Q))
            for h,idr in enumerate((id1,id2)):
                V=unit(idr,kb);Y=T-V
                prevY=prev.get((p,h),np.zeros_like(Y))
                ledger[l,site,:,h,0]=(Q*Y).sum(1)
                ledger[l,site,:,h,1]=((Q-prevQ)*(Y+prevY)*.5).sum(1)
                ledger[l,site,:,h,2]=((Y-prevY)*(Q+prevQ)*.5).sum(1)
                ledger[l,site,:,h,3]=(Q*(T-train[kb])).sum(1)
                ledger[l,site,:,h,4]=(Q*(V-train[kb])).sum(1)
                prev[p,h]=Y
                for a,(tag,layer,pos)in enumerate(SITES27):
                    if l!=layer or p!=pos:continue
                    r=j if not h else k
                    explicit=C[a+1,o,t,t]-C[a+1,o,np.where(d,r,t),np.where(d,t,r)]
                    err=float(abs(explicit-beta[a]*ledger[l,site,:,h,0]).max())
                    need(err<1e-10,'fixed block '+tag);errors.append(err)
                    if h:coords[a]=(Q[primary]*Y[primary])*beta[a]
            prev[p,'q']=Q
        if l%3==0:log('hs'+str(l),l+1,42)
    v=ledger[...,0];part=ledger[...,1:3]
    need(len(errors)==10 and abs(v-part.sum(-1).cumsum(0)).max()<1.e-11,'increments')
    need(abs(v-ledger[...,3]+ledger[...,4]).max()<1.e-11,'components')
    cases=[]
    for ix,u in enumerate(np.flatnonzero(primary)):
        row=entries[u].copy()
        for a,(tag,layer,pos)in enumerate(SITES27):
            vector=coords[a,ix];top=int(np.argmax(abs(vector)))
            row[tag]=vector.sum();row[tag+'_largest']=top;row[tag+'_signed']=vector[top]
        cases.append(row)
    rows=[]
    for tag in ('A','B'):
        for outcome in (True,False):
            sub=(extract('roster')==tag)&(lost==outcome)
            for grouping,mask in [('hardest',sub&primary),('allFour',sub)]:
                for a,(key,L,pos)in enumerate(SITES27):
                    s=POSITIONS28.index(pos)
                    z=ledger[:,s,mask]
                    for l in range(41):
                        x=z[l,:,1,0];g=z[l,:,0,0]
                        y=beta[a]*x
                        rows.append(dict(pool=tag,lost=outcome,views=grouping,n=int(mask.sum()),endpoint=key,layer=l,atEndpoint=int(l==L),
                          raw=float(x.mean()),oldRaw=float(g.mean()),gap=float(y.mean()),favor=int((y>1e-7).sum()),against=int((y< -1.e-7).sum()),
                          target=float(z[l,:,1,3].mean()*beta[a]),competitor=float(z[l,:,1,4].mean()*beta[a]),
                          queryChange=float(z[l,:,1,1].mean()*beta[a]),candidateChange=float(z[l,:,1,2].mean()*beta[a])))
    archive20(T28,trajectory=ledger,primary=primary,coords=coords,subjects=t,side=d,order=o,old=j,new=k,lost=lost)
    log('trace',42,42)
    return dict(n=len(t),principal=int(primary.sum()),error=max(errors),positions=POSITIONS28,
      limit='Query and candidate changes symmetrically split the product interaction. Values for layers other than the named endpoint are diagnostic continuations of a fixed coefficient. Competitors fixed from already observed scores. No causal layer inference. Coordinates for principal rows use primary index order.'),cases,rows
if __name__=='__main__':
    stage28(T28,trace28,SPEC28['allocation'],[F28,D28])
