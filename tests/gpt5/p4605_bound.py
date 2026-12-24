"""Local derivative trade-off. Convex-hull certificate checked in the empirical Gram metric."""
import json,sys
from pathlib import Path
import numpy as np
U=Path(__file__).resolve().parent/'result/p4605'
def maximin(G):
    # Feasible projected ascent direction and feasible convex mixture for every iterate.
    w=np.full(len(G),1/len(G))
    for count in range(30000):
        a=G@w
        i=int(a.argmin());j=int(np.where(w>1e-14,a,-np.inf).argmax())
        high=np.sqrt(w@a);low=max(0,float(a[i]/high))
        if high-low<1e-7:break
        amount=min(w[j],(a[j]-a[i])/(G[i,i]+G[j,j]-2*G[i,j]))
        w[j]-=amount;w[i]+=amount
    assert min(w)>=0 and abs(w.sum()-1)<1e-9 and high-low<1e-5
    return dict(lo=low,hi=float(high),weights=w.tolist(),iterations=count+1)
def analyse(d,partial):
    f=np.load(d/'stats.npz');hist=json.loads((d/'history.json').read_text())
    out={}
    for side in range(2):
        tr=np.arange(32)*6+3*side
        b=np.arange(32)*6+3*(1-side)
        z=np.array(json.loads((U/'panel.json').read_text())['colors'])
        same=z[:,None]==z[None,:];diff=~np.eye(len(z),dtype=bool)
        e=[]
        for j,stage in enumerate(hist[f'joint8_{side}']):
            H=f['K'+str(j)+'_'+str(stage['slot'])]
            scale=np.sqrt(H.diagonal());C=H/scale[None,:]/scale[:,None]
            A=C[np.ix_(tr,tr)];v=C[np.ix_(tr,b)]
            r=dict(within=float(v.diagonal().mean()),same=float(A[diff&same].mean()),different=float(A[~same].mean()),minEig=float(np.linalg.eigvalsh(C).min()))
            assert r['minEig']>0
            for key,ids in [('free',None),('paired',b),('all',np.r_[b,b+1,np.arange(32)*6+2,np.arange(32)*6+5])]:
                G=A.copy()
                if ids is not None:
                    M=C[np.ix_(tr,ids)];G-=M@np.linalg.solve(C[np.ix_(ids,ids)],M.T)
                r[key]=maximin((G+G.T)/2)
            e.append(r)
            print(side,j,*[round(a,5)for a in [r['within'],r['same'],r['different'],r['minEig'],*[r[k]['hi']for k in ['free','paired','all']]]])
        out[str(side)]=e
    if not partial:
        assert min(map(len,out.values()))==8
        (U/'bound.json').write_text(json.dumps(out,indent=1),encoding='utf8')
if __name__=='__main__':analyse(U/sys.argv[1]/'local',len(sys.argv)>2)
