"""Post hoc check of the link with P4779. Exact Walsh expansion of the balanced eight cells."""
from p4780_stats import *
import p4780_stats as d
def main():
    d.load();ar=[];cells=[]
    i=a[d.valid&(style=='full')]
    signs=np.stack([2*rank[x]-1 for x in 'HDF'])
    for k in ['clean','F','D','H','all','allEqual','head7','fixGU','headGU','cue','out','suffix']:
        for label,values in [('U',d.U),('m',d.m),('z',d.Z)]:
            y=values[:,j(k)]
            r=dict(arm=k,metric=label)
            for s in ['H','D','F','HDF']:
                f=np.prod([signs['HDF'.index(x)]for x in s],0)
                r[s]=np.mean(2*f[i]*y[i])
            both=signs.sum(0)
            r['total'],r['lo'],r['hi']=ci(8*((both==3).astype(int)-(both==-3))*y,i)
            assert abs(r['total']-sum(r[s]for s in ['H','D','F','HDF']))<1e-6
            ar.append(r)
        for u in range(8):
            target=np.array([2*((u>>b)&1)-1 for b in (2,1,0)])
            ii=i[(signs[:,i]==target[:,None]).all(0)]
            assert len(ii)*8==len(i)
            cells.append(dict(arm=k,rankHDF=''.join(str(x)for x in (target+3)//2),n=len(ii),
                pos=(d.U[ii,j(k)]>0).sum(),meanUp=d.U[ii,j(k)].mean(),product=d.Z[ii,j(k)].mean(),
                margin=d.m[ii,j(k)].mean(),correct=d.hit[ii,j(k)].sum()))
    table('joint.csv',ar);table('cells.csv',cells)
    print(ar[0],ar[1])
if __name__=='__main__':main()
