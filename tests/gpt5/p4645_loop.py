"""Test whether paired anti-symmetric contributions sum to zero round closed name cycles."""
from p4645_score import *
def run(tag):
    check_write(Y,1<<24)
    a=np.load(Y/(tag+'_items.npz'));i,j=a['i'],a['j'];f=a['group']
    y=a['margin'];r=np.arange(len(i))^1
    d=y-y[:,:1]
    # Control is a single natural score per species. Repeated FP32 batches differ slightly.
    ref=y[np.unique(i,return_index=True)[1][np.searchsorted(np.unique(i),i)],0]
    assert abs(ref-y[:,0]).max()<.002
    d[:,0]=ref[r]-ref
    m=(d-d[r])/2
    edges={int(i[k]):k for k in range(0,len(i),2)}
    assert len(edges)==len(i)//2
    groups=[];target=[]
    while edges:
        first=min(edges);cur=first;ids=[]
        while cur in edges:
            k=edges.pop(cur);ids.append(k);cur=int(j[k])
        if len(ids)==1:continue
        assert first==cur and len(ids)>=3 and len(set(f[ids]))==1
        groups.append(ids);target.append(f[ids[0]])
    fam=np.array(target);n=np.array(list(map(len,groups)))
    e=np.stack([sq(m[idx]).sum(0)for idx in groups])
    v=np.stack([sq(m[idx].sum(0))for idx in groups])
    assert np.max(v[:,0])<1.e-15 and (e>0).all()
    # Every held edge in a loop shares the same prediction residual after summing the rest.
    def calc(x):
        row=dict(n=int(x.sum()),edges=int(n[x].sum()),fam=len(set(fam[x])))
        for z in [0,1,2,3,4,7]:
            row[z]=dict(relative=ratio(fam[x],(v/e)[x,z],np.ones(x.sum())),
                  gain=ratio(fam[x],(e[:,z]/n-v[:,z])[x],(e[:,z]/n)[x]))
        return row
    out={name:calc(x)for name,x in [('all',n>=3),('tri',n==3),('mid',(n>=4)&(n<=6)),('long',n>=7)]}
    write(Y/(tag+'_loop.json'),out)
    for k,b in out.items():print(k,b['n'],b['edges'],b['fam'],b[7])
if __name__=='__main__':run(sys.argv[1])
