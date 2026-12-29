"""Diagnostics frozen before access to any P4745 new outcomes; descriptive only.
Positive/negative transitions compared over all rows. Do not infer cause conditional on final sign."""
from p4745_score import *
def analysis(tag):
    d=R/tag;a=np.load(d/'trace.npz');s=np.load(d/'scores.npz')
    u=a['entry'];v=a['output'];z=center(s['logits'].astype(float));ref=z[1]-z[0]
    # Direct head, normalized head, five suffix lens increments. Final normalized lens equals actual.
    paths=[u,a['lin0']]+[a['lens'+str(j)]for j in range(6)]+[v]
    seq=np.stack(paths);dep=seq[:-1]
    ca,cm,cb=[a[j]for j in ('stopAtt','stopMLP','stopBoth')]
    effects=np.stack([.5*((cm-cb)+(v-ca)),.5*((ca-cb)+(v-cm)),v+cb-ca-cm],1)
    assert abs(effects[:,0]+effects[:,1]+cb-v).max()<1e-9
    b=np.load(d/'branches.npz')
    # Direction advantage separately from amplitude for each paired error contrast.
    def parts(j):
        l=z[j]-z[0];r=z[j+1]-z[0]
        D=(dot(l,ref)-dot(r,ref))*2/5
        cost=(dot(r,r)-dot(l,l))/5
        angle=norm(ref)*(norm(l)+norm(r))*(cos(l,ref)-cos(r,ref))/5
        assert np.max(abs(D+cost-(mse(z[j+1]-z[1])-mse(z[j]-z[1]))))<1e-9
        return np.stack([angle,D-angle,cost,D+cost],1)
    energies=np.stack([parts(j)for j in (2,4,6)],1)
    def summary(mask):
        if not mask.any():return None
        neg=mask&(u<=0);up=neg&(v>0);dn=mask&(u>0)&(v<=0)
        def sign(x):return int((mask&(x>0)).sum())
        def explain(q):
            return dict(fromFreeRMS=np.mean((q[mask]-v[mask])**2)**.5,positive=sign(q),rise=int((neg&(q>0)).sum()),
                        retained=int((up&(q>0)).sum()),fall=int((dn&(q<=0)).sum()),net=(v-q)[mask].mean())
        def stable(where,sg):
            # First positive (or negative) point after which the sign does not change again.
            return np.bincount((np.arange(len(dep))[:,None]*((dep[:,where]*sg)<=0)).max(0)+1,minlength=9).tolist()
        out=dict(n=int(mask.sum()),neg=int(neg.sum()),up=int(up.sum()),down=int(dn.sum()),
            gainEntry=seq[:,mask].mean(1).tolist(),stableUp=stable(up,1),stableDown=stable(dn,-1),
            reverseStrong=int((mask&(u<-.05)&(v>.05)).sum()),reverseWeak=int((up&(abs(u)<.01)).sum()),
            effects=effects[mask].mean(0).tolist(),absolute=abs(effects[mask]).mean(0).tolist(),
            arms={k:explain(a[k])for k in ['lin0','lens0','fixed0','lin5','stopAtt','stopMLP','stopBoth','ownAtt','ownMLP','ownBoth']},
            budgets=(energies[mask].mean(0)/mse(ref[mask]).mean()).tolist())
        return out
    out={key[5:]:summary(a[key]) for key in a.files if key.startswith('mask_')}
    out['interval']=ci(np.c_[v-u,v-cb,effects,abs(effects)]).tolist()
    out['positiveGapByStage']=[int(((u<=0)&(w>0)&a['mask_main']).sum())for w in dep]
    out['matchedControl']=dict()
    for j in [4,5,6,7,8,9,16]:
        vv=z[j]-z[0];m=a['mask_main']
        out['matchedControl'][str(j)]=[cos(ref,vv)[m].mean(),mse(vv)[m].mean(),mse(vv-ref)[m].mean()]
    np.savez(d/'turn.npz',path=seq,fixedEffects=effects,energy=energies)
    write(R/f'{tag}_turn.json',out)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:analysis(tag)
