"""Cross-name and cross-order tests, with paired source identity, scalar calibration and wrong-donor controls."""
from p4545_base import *
from p4545_effects import fixtures,NAMES
from p4545_baseline import protocol45
DESIGN=dict(SCOPE45,transfer='Predict centered W-F of one register from same directional pair under the other, same order. Include W, near, top32, modules, actual V28 and V30 and terminal hs12. Same register other order W is a positive comparator. Cross direct and scalar OLS without intercept on all other families, equal genus. Freeze each out-of-fold prediction for descriptive 4000 family bootstrap. No earlier outcome selection. Also predict each homologous pathway from itself, score separately.',
 panels='All and both end matched (primary/same separate), and no shared name token within each plant across registers; paired, no label filtering. Matched wrongV controls use eligible directions with exact prefix length, equal end-match status and same-reference third species. Compare same-control fixed across orders additionally. Negative controls compare only identical recipient rows and same support. Exclude strata with fewer than four families. No transfer claim unless gain CI positive against no change and wrongV, both precision/order/register, and zero token overlap.')
def folds(m,rows):
    g=m['genus'][rows];f=m['family'][rows]
    _,gi,c=np.unique(g,return_inverse=True,return_counts=True)
    fam,fi=np.unique(f,return_inverse=True)
    def outside(x):
        sums=np.bincount(fi,x/c[gi])
        return sums.sum()-sums[fi]
    def scale(xx,xy):
        v=outside(xx)
        return np.divide(outside(xy),v,out=np.zeros_like(v),where=v>1.e-18)
    return group(f,g),scale,len(fam),len(c)
def run(d,store):
    z,L,m,match=fixtures()
    for l in HEAD:L['V'+str(l)]=unpack(z['V'+str(l)])
    hs=np.load(D/'route/local/hs12.npy',mmap_mode='r')
    ids=np.arange(len(hs));pairs=ids.reshape(-1,2,2,2);same=z['same']
    info=np.load(D/'panel/local/ids.npz')
    tokens=[set(t[s:e+1]) for t,s,e in zip(info['tok'],info['start'],info['end'])]
    no=np.array([not tokens[k]&tokens[k^4]for k in ids])
    require(np.array_equal(m['subject'],m['subject'][ids^4]),'same species')
    data=[];controls=[]
    for name,arr in list(L.items())+[('hs12',hs)]:
        hidden=name=='hs12';final=name in ['native','read']
        if hidden:
            L0=unpack(arr[:,0]).astype(np.float32)
            ref=unpack(arr[:,1]).astype(np.float32)-L0
        else:
            ref=arr[:,1]-arr[:,0]
        arms=['W','orderW','near','top32']
        if final:arms+=['top1','top8','drop32','active','value32','V','pinMLP','mlpChange','fixed256','oracle256']
        for arm in arms:
            if arm=='orderW':cur=ref[ids^2]
            elif arm=='W':cur=ref
            elif hidden:cur=unpack(arr[:,2 if arm=='top32'else 3]).astype(np.float32)-L0
            elif arm=='mlpChange':cur=arr[:,1]-arr[:,18]
            else:cur=arr[:,NAMES.index(arm)]-arr[:,0]
            # Same direction across names, except same-name positive comparator.
            x=cur if arm=='orderW' else cur[ids^4]
            xx=sq(x).astype(float)
            for dest in (['W'] if arm in ['W','orderW'] or not final else ['W','homologous']):
                y=ref if dest=='W' else cur
                yy=sq(y).astype(float);xy=dot(x,y).astype(float)
                for pool,p in [('primary',pairs[:413]),('same',pairs[413:])]:
                    for reg in [1,0]:
                        for order in [0,1]:
                            ab=p[:,reg,order]
                            for subset,take in [('all',np.ones(len(ab),bool)),('bothEnd',same[ab[:,0]]&same[ab[:,0]^4]),('noOverlap',no[ab].all(1))]:
                                if subset!='all' and arm not in ('W','orderW','top32','near'):continue
                                a=ab[take];agg,scale,nf,ng=folds(m,a[:,0])
                                if nf<4:continue
                                X,Y,D0=[v[a].mean(1)for v in (xx,yy,xy)]
                                slope=scale(X,D0)
                                error=Y-2*slope*D0+slope*slope*X
                                A,B,C,E=agg([X,Y,D0,error]).T
                                if not ((A>0)&(B>0)).all():continue
                                rr=dict(mode=name,pool=pool,reg=reg,order=order,arm=arm,target=dest,subset=subset,n=len(a),
                                    genera=ng,families=nf,scaleMin=slope.min(),scaleMax=slope.max())
                                bounds(rr,'R',1-E/B);bounds(rr,'direct',(2*C-A)/B);bounds(rr,'cos',C/np.sqrt(A*B))
                                data.append(rr)
        if not final:continue
        ref=arr[:,1]-arr[:,0];wrong=arr[:,17]-arr[:,0]
        for pool,p in [('primary',pairs[:413]),('same',pairs[413:])]:
            for reg in [1,0]:
                for order in [0,1]:
                    r=p[:,reg,order].ravel()
                    for subset,mask in [('strict',match['strict']),('stable',match['strict']&match['stable']&match['strict'][ids^2])]:
                        a=r[mask[r]];agg,scale,nf,ng=folds(m,a)
                        if nf<4:continue
                        for test,target in [('local',a),('cross',a^4)]:
                            X=ref[a];Y=ref[target];B=wrong[a]
                            E=sq(Y)
                            h=scale(sq(X),dot(X,Y));g=scale(sq(B),dot(B,Y))
                            loss=sq(Y-X*h[:,None]);err=sq(Y-B*g[:,None])
                            if not (agg([E])>0).all():continue
                            rr=dict(mode=name,pool=pool,source=reg,order=order,subset=subset,task=test,n=len(a),genera=ng,families=nf)
                            ratios(rr,agg,correct=(E-loss,E),wrong=(E-err,E),gain=(err-loss,E),wrongDirect=(E-sq(Y-B),E))
                            controls.append(rr)
    check41(d,'cross.csv',data,store);check41(d,'negative.csv',controls,store)
    print(len(data),len(controls))
if __name__=='__main__':
    calc(protocol45('cross',DESIGN,['baseline','effects','cross'],['baseline','match']),run)
