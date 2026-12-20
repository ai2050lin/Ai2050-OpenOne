"""Post-hoc stress tests: remove automatic matches and replace unit cross-name gains by out-of-family rescaling."""
from p4544_base import *
SPEC=dict(SCOPE44,diagnostic='Descriptive after inspecting results. Recheck whether lastState works for pairs with at least one changed token after two or more previous name tokens, separating shared-prefix scientific names, compare exact frameState and lastState and topState. Compare same species across names with fitted rescaling as raw transfer confounds direction and magnitude. Fit a scalar on other families only, training equal genus. Report fixed out-of-fold predictions with uncertainty conditional on fitted coefficients, not independently validated.')
def run(d,store):
    X,raw,ix,u,j,ids,end,diff,same,tok=layout42();m=X['meta']
    valid=raw[:-4];first=(diff|same).argmax(1);long=(diff&(np.arange(64)[None]>=first[:,None]+2)).any(1)
    lookup={v:i for i,v in enumerate(valid)}
    item=np.array([[lookup[8*r+x]for x in range(8)] for r in range(413) if 8*r in lookup and 8*r+4 in lookup]).reshape(-1,2,2,2)
    require(len(item)==52,'paired')
    z=np.load(D/'predict/local/intervene.npz');q=np.load(SRC43/'frame/local/intervene.npz')
    rows=[];paired=[]
    for mode in ['native','read']:
        L=center(z[mode][:,:,:11].astype(float));F=L[:,0];W=L[:,1];target=W-F
        states=dict(topState=L[:,14],lastState=L[:,15],frameState=center(q[mode][:,11,:11].astype(float)),frame=L[:,4],top=L[:,6],last=L[:,9])
        for rec,ab,_ in cohorts(m,ix,raw):
            if rec['pool']!='primary':continue
            for status in [True,False]:
                group0=ab[long[ab[:,0]]==status]
                f=m['family'][ix[group0[:,0]]];g=m['genus'][ix[group0[:,0]]]
                if len(set(f))<4:continue
                agg=group(f,g);e=sq(target[group0]).mean(1)
                if not (agg([e])>0).all():continue
                base=sq((states['topState']-W)[group0]).mean(1)
                for k,v in states.items():
                    row=dict(mode=mode,order=rec['order'],reg=rec['reg'],late=int(status),n=len(group0),families=len(set(f)),genera=len(set(g)),arm=k)
                    err=sq((v-W)[group0]).mean(1)
                    ratios(row,agg,R=(e-err,e),vsTopState=(base-err,e));rows.append(row)
        g=m['genus'][ix[item[:,0,0,0]]];f=m['family'][ix[item[:,0,0,0]]]
        agg=group(f,g);freq=np.unique(g,return_inverse=True,return_counts=True)[1:]
        weight=1/freq[1][freq[0]]
        for order in [0,1]:
            for reg in [0,1]:
                for name,vec in [('otherW',target),('topState',states['topState']-F),('lastState',states['lastState']-F)]:
                    y=target[item[:,reg,order]];x=vec[item[:,1-reg,order]]
                    qy=sq(y).mean(1);qx=sq(x).mean(1);xy=dot(x,y).mean(1)
                    train=weight[None,:]*(f[:,None]!=f[None,:])
                    slope=(train@xy)/(train@qx)
                    err=sq(y-x*slope[:,None,None]).mean(1)
                    item0=dict(mode=mode,order=order,targetReg=reg,model=name,n=len(item),minSlope=min(slope),maxSlope=max(slope))
                    ratios(item0,agg,R=(qy-err,qy),direct=(2*xy-qx,qy))
                    X2,Y2,XY=agg([qx,qy,xy]).T
                    bounds(item0,'cos',XY/np.sqrt(X2*Y2))
                    paired.append(item0)
    for k,v in [('length',rows),('scale',paired)]:check41(d,k+'.csv',v,store)
    print('stress tests',len(rows),len(paired))
if __name__=='__main__':
    calc(protocol('length',SPEC,['length'],['guard']),run)
