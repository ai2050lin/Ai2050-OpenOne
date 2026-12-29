"""Additional diagnostics. Fixed matched lexical controls; attribute transfer after item centering."""
from p4752_geometry import *
from p4752_score import ci
def control(tag):
    rows=read(R/'rows.json');d=R/tag;doc=read(R/(tag+'.json'))['rows']
    names=[r['name'] for r in rows[:4096:8]]
    bits=[{r['ids'][i]for i in r['N']} for r in doc[:4096:8]]
    length=[len(r['N']) for r in doc[:4096:8]]
    g=[{w[i:i+3]for i in range(len(w)-2)}for w in names]
    matches=[]
    for i,w in enumerate(names):
        if i%16<8:continue
        def ok(j):return j%16<8 and length[i]==length[j]and not bits[i]&bits[j]and not g[i]&g[j]
        same=[j for j in range(512) if j//16==i//16 and ok(j)]
        other=[j for j in range(512) if j//16!=i//16 and ok(j)]
        if same and other:matches.append((i,same,other))
    def test(X):
        # fit item centres, mean over four attributes, no train/test noun overlap
        h=X[:4096].reshape(512,2,4,-1)
        fit=np.arange(512)%16<8
        q=h.mean(2)
        u=unit(q-q[fit].mean(0,keepdims=True))
        r=u[:,1]@u[:,0].T
        gaps=collections.defaultdict(list)
        for i,a,b in matches:gaps[i//16].append(float(r[i,a].mean()-r[i,b].mean()))
        # different question phrasing, centred over same object.
        ref=h[fit,0].mean(0);ref=unit(ref-ref.mean(0))
        value=unit(h[~fit,1]-h[~fit,1].mean(1,keepdims=True))
        score=value@ref.T
        win=score==score.max(2,keepdims=True)
        p=(win/win.sum(2,keepdims=True)).mean(0)
        return dict(categoryGap=ci([np.mean(x)for x in gaps.values()]),attrTransfer=float(np.trace(p)/4),confusion=p.tolist())
    out={};layers=read(d/'audit.json')['points']
    for j in layers:
        for name,X in zip(['name','question','last'],np.load(d/f'h{j}.npy',mmap_mode='r')):
            out[name+str(j)]=test(X)
    for j in [layers[-2],layers[-1]-1]:out['mlp'+str(j)]=test(np.load(d/f'z{j}.npy',mmap_mode='r'))
    u=np.load(d/'route.npy',mmap_mode='r')
    for j,r in enumerate(u):
        for g1,start in [('mass',0),('write',3)]:out[g1+str(j)]=test(r[:,:,(start,start+1,start+2)].reshape(len(rows),-1))
    write(R/(tag+'_transfer.json'),dict(pairs=matches,stats=out))
    print(tag,len(matches),{k:np.round([x['categoryGap'][0],x['attrTransfer']],4).tolist()for k,x in out.items() if k in ['name0','name8','question8','last8','last14','last'+str(layers[-1]),'mlp'+str(layers[-2])]})
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:control(tag)
