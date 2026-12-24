"""Post-hoc derivative-only positive control. No tuning of the actual updates."""
from p4602_score import *
def diagnose():
    dr=sealed();doc=material62();pairs=doc['pairs'];K=np.load(dr/'kernel.npy').astype(float)
    c=[];xs=[];stats={}
    for pair,k in zip(pairs,K):
        sub=[];yes=[]
        for i,ij in enumerate(perm):
            w=k[np.ix_(ij,ij)]
            aa,bb=pair['ab'][::1-2*i]
            yes.append(not set(aa['token'][0])&set(bb['token'][1]))
            arms1=[]
            for ext in (None,1,3,9):
                idx=[0,2,6,7,8];dose=[.5,0.,0.,0.,0.]
                if ext:
                    idx.append(ext);dose.append(.5)
                r=np.linalg.solve(w[np.ix_(idx,idx)],dose)
                change=w[:,idx]@r
                need(abs(change[idx]-dose).max()<1e-6,'K constraints')
                norm=np.sqrt(r@dose)
                arms1.append([norm,change[4],change[10],change[4]-change[10],change[13],change[15],
                    change[13]-change[15],abs(change[10]),abs(change[15]),abs(change[14])])
            sub.append(arms1)
        xs.append(sub);c.append(yes)
    xs=np.array(xs);c=np.array(c)
    names=['norm','true2','false2','gap2','true3','false3','gap3','absFalse2','absFalse3','absLatinFalse3']
    for g in [85,98]:
        f=Families(pairs,g)
        z=dict(cleanDirections=int(c[f.on].sum()),cleanPairs=int(c[f.on].all(1).sum()))
        for j,n in enumerate(['single','extraLatin','extraTrue','extraWrong']):
            z[n]={k:f.avg(v)for k,v in zip(names,np.moveaxis(xs[:,:,j],-1,0))}
            z[n]['normRatio']=f.avg(xs[:,:,j,0]/xs[:,:,0,0])
        stats[str(g)]=z
    np.savez(D/'diagnosis.npz',data=xs,clean=c)
    save(D/'diagnosis.json',dict(time=time.strftime('%Y-%m-%d %H:%M:%S'),hash=sha(D/'diagnostic.md'),stats=stats))
    for g,z in stats.items():
        print(g,z['cleanPairs'],z['cleanDirections'])
        for k in ['single','extraLatin','extraTrue','extraWrong']:
            print(k,*(round(z[k][p],5) for p in ['gap2','gap3','absFalse2','absFalse3','normRatio']))
if __name__=='__main__':diagnose()
