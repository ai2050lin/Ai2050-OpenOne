"""Post-hoc falsification: remove a training-only projection on the automatically telescoping baseline."""
from p4645_score import *
def run(tag):
    check_write(Y,1<<23)
    p=verified45(tag[0]+'map1')
    a=np.load(Y/(tag+'_items.npz'));i,j=a['i'],a['j'];f=a['group']
    y=a['margin'];r=np.arange(len(i))^1
    fit=centre(np.load(p/'fit.npy').astype(float));b=fit[:,0];d=b[np.arange(len(b))^1]-b
    L=np.linalg.solve(d.T@d+.1*np.eye(11),d.T@(fit[:,7]-b))
    delta=y[r,0]-y[:,0];diff=y[:,7]-y[:,0]
    expected=delta@L
    residual=diff-expected
    edges={int(i[k]):k for k in range(0,len(i),2)}
    groups=[]
    while edges:
        start=min(edges);cur=start;ids=[]
        while cur in edges:
            k=edges.pop(cur);ids.append(k);cur=int(j[k])
        if len(ids)>1:
            assert cur==start
            groups.append(np.array(ids))
    m=lambda x:(x-x[r])/2
    out=dict(projection=ratio(f,sq(diff)-sq(residual),sq(diff)))
    def test(op,target):
        errors=[];raw=[];family=[]
        for group in groups:
            # Exclude both directions of the missing edge and estimate its odd effect.
            for ids in [group,r[group]]:
                estimate=op[ids]-op[ids].sum(0)
                errors.append(sq(estimate-target[ids]).mean())
                raw.append(sq(target[ids]).mean())
                family.append(f[ids[0]])
        return ratio(np.asarray(family),np.subtract(raw,errors),np.array(raw))
    out.update(residual=test(m(residual),m(residual)),full=test(m(diff),diff),direct=test(diff,diff))
    write(Y/(tag+'_loopcheck.json'),out);print(tag,out)
if __name__=='__main__':run(sys.argv[1])
