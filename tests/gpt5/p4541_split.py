"""Path decomposition and finite-precision sensitivity. Algebra on measured arms, no model fitting."""
from p4541_base import *
def tensors(d):
    z=np.load(d/'bridge.npz')
    result={}
    for mode in ('native','read','fp'):
        L=z[mode][...,:11].astype(float)
        F,H,A,B,M,Q,S,T=center(L).transpose(1,0,2)
        y=H-F;i=H-A-B+F;r=M-A;g=H-M-B+F
        q=(Q-A+M-S)/2;s=(S-A+M-Q)/2
        require(np.allclose(r+g,i,atol=1e-10) and np.allclose(q+s,r,atol=1e-10),'two consistent allocations')
        result[mode]=dict(Y=y,I=i,J=y-i,R=r,D=g,Q=q,S=s,rev=F-T,L=L)
    return result
def run(d,write):
    X=fields('eval');s,pairs=grids(X);m=X['meta'];idx=m['primary']
    Z=tensors(DIR/sys.argv[1]/'local')
    require(np.allclose(Z['native']['I'],X['I'],rtol=0,atol=1e-5),'I same')
    summary=[];stability=[];choices=[]
    for i in range(2):
        for j in range(2):
            ids=s[idx[s[:,0,0]],i,j]
            for pool,ix in [('one',ids)]+[(k,v[:,:,i,j])for k,v in pairs.items()]:
                simple=ix.ndim==1
                sel=ix if simple else ix[:,0]
                g=m['genus'][sel];f=m['family'][sel]
                agg=group(f,None if simple else g)
                def diff(a):return a[ix] if simple else a[ix[:,0]]-a[ix[:,1]]
                base=dict(reg=i,order=j,pool=pool,n=len(ix),genera=len(set(g)),families=len(set(f)))
                for mode,v in Z.items():
                    y,I,r,h,q,u,rev=[diff(v[k])for k in ['Y','I','R','D','Q','S','rev']]
                    row={**base,'mode':mode}
                    ratios(row,agg,addR=(sq(y)-sq(I),sq(y)),routeR=(sq(I)-sq(h),sq(I)),remainR=(sq(I)-sq(r),sq(I)),
                        routeProj=(dot(I,r),sq(I)),routePower=(sq(r),sq(I)),queryR=(sq(r)-sq(u),sq(r)),queryProj=(dot(r,q),sq(r)),
                        reciprocal=(sq(r)-sq(r-rev),sq(r)),routeVsTotal=(sq(r),sq(y)),intMs=(sq(I),np.ones(len(ix))))
                    summary.append(row)
                for a,b in [('native','read'),('native','fp'),('read','fp')]:
                    row={**base,'a':a,'b':b}
                    for k in ['Y','I','R','D']:
                        v,w=diff(Z[a][k]),diff(Z[b][k])
                        ratios(row,agg,**{k+'R':(sq(w)-sq(v-w),sq(w)),k+'revR':(sq(v)-sq(v-w),sq(v)),k+'power':(sq(w),sq(v))})
                    stability.append(row)
            old=[];alt=[]
            for mode in ('native','read','fp'):
                z=Z[mode];L=z['L'][ids]
                F,H,A,B,M,Q,S,T=win(L).T
                truth=m['gold'][ids]
                add=win(L[:,2]+L[:,3]-L[:,0])
                noRoute=win(L[:,2]+L[:,3]-L[:,0]+z['D'][ids])
                routeOnly=win(L[:,2]+L[:,3]-L[:,0]+z['R'][ids])
                old.append(H!=add);alt.append(H)
                choices.append(dict(reg=i,order=j,mode=mode,n=len(ids),orig=sum(F==truth),joint=sum(H==truth),total=sum(H!=F),
                    nonadd=sum(H!=add),fixedVsFree=sum(M!=A),q=sum(Q!=A),selfKV=sum(S!=A),removingRouteErrors=sum(H!=noRoute),
                    routeOnlyErrors=sum(H!=routeOnly),overlapNative=sum(old[0]&old[-1]),bothDisagreeSameH=sum(old[0]&old[-1]&(alt[0]==H)),agreeH=sum(alt[0]==H)))
    for k,lst in zip(['parts','precision','outcomes'],[summary,stability,choices]):check41(d,k+'.csv',lst,write)
    print([(r['mode'],r['pool'],*[round(r[k],4)for k in ['addR','routeR','routeProj','queryR','reciprocal']])for r in summary[:9]])
    print(choices[0],choices[2])
if __name__=='__main__':
    p=plan(dict(note='I=route R=Afix-A and D=H-Afix-B+F. Equal allocation for Q vs current K,V. R2 for dropping a term and projection reported separately. Sensitivity R2 uses b as reference; no independent precision ground truth.'),['split'],[sys.argv[1]])
    cpu(sys.argv[2],p,run)
