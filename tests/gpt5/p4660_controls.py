"""Exploratory null for apparent per-item rank and a control for overlapping tokens."""
from p4660_metrics import *
def controls(tag):
    items=read(B/'pairs.json')
    refs=np.load(B/'test_refs.npy')
    allrefs=(refs>=0).all((0,2))
    _,D,J,_=measurements(tag,True)
    rows=[]
    for j in range(2):
        use=allrefs.copy()
        for model in tags:
            text=read(B/(model+'.json'))
            def tokens(i):
                row=text[j*len(text)//2+items[i]['index']*2]
                return set(row['ids'][row['start']:row['end']])
            for i,(pair,same,different) in enumerate(refs[j]):
                if use[i] and tokens(i)&(tokens(same)|tokens(different)):use[i]=False
        stats={}
        decompose(stats,D[j])
        n=int(allrefs.sum())
        H=J[1,j]-J[0,j]
        # Each shuffled probe retains its color covariance. Equalise lengths to
        # isolate co-alignment of the six directions for the same recipient.
        normed=units(H)
        def top(X):
            val=np.linalg.eigvalsh(X@X.transpose(0,2,1))
            return val[:,-2:].sum(1)/6
        assert np.allclose(squared(normed[allrefs]),1/11)
        observed=top(normed)
        rng=np.random.default_rng(4660+j)
        null=np.zeros(len(items))
        for _ in range(256):
            cols=[normed[allrefs,k][rng.permutation(n)]for k in range(6)]
            null[allrefs]+=top(np.stack(cols,axis=1))/256
        stats['coherence']=(observed,1)
        stats['scrambled']=(null,1)
        stats['coherenceGap']=(observed-null,1)
        unique=[len(np.unique(refs[j,allrefs,k]))for k in range(3)]
        peak=[int(np.bincount(refs[j,allrefs,k]).max())for k in range(3)]
        # Count semantic color strata and shared comparison units.
        coverage={colors[c]:sum(1 for i in np.flatnonzero(allrefs) if items[i]['gold']==c)for c in range(11)}
        rows.append(dict(main=summarize(items,allrefs,stats),disjoint=summarize(items,use,stats),
            unique=unique,peak=peak,disjoint_n=int(use.sum()),
            disjoint_groups=len({items[i]['group']for i in np.flatnonzero(use)}),coverage=coverage))
    write(B/(tag+'_controls.json'),rows)
    print(tag,rows[0]['coverage'])
if __name__=='__main__':
    check_write(B,128<<20)
    with threadpool_limits(limits=4):
        for tag in sys.argv[1:]or tags:controls(tag)
