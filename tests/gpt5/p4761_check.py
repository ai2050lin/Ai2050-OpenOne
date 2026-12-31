"""Independent reconstruction of marginal interventions from the published token logs and phase consistency."""
from p4761_score import *
import itertools,json
def check():
    allcases=[json.loads(l) for l in (R/'case_results.jsonl').read_text('utf8').splitlines()]
    summaries=read(R/'conclusion.json')['models']
    assert len(allcases)==3*N
    out={}
    for k in MODELS:
        r=[a for a in allcases if a['model']==k]
        assert len(r)==N
        p=np.load(R/k/'phrases.npz');lp=p['lp'].astype(np.float64)
        lp=np.where(p['mask'],lp,0).sum(-1)
        m={n:z[::2]-z[1::2]for n,z in zip(A,lp)}
        for i,a in enumerate(r):
            for n,b in a['candidate'].items():assert abs(b['margin']-m[n][i])<1e-6
        def key(t):
            e=lambda x,y:'B'if x and y else 'K'if x else 'V'if y else '0'
            return 'p'+e(*t[:2])+'g'+e(*t[2:])
        cov={}
        for j,title in enumerate(['pK','pV','gK','gV']):
            cells={}
            for bg in itertools.product([0,1],repeat=3):
                src=list(bg);src.insert(j,0);v=key(src);src[j]=1;u=key(src)
                cells[u+'-'+v]=m[u]-m[v]
            avg=np.mean(list(cells.values()),axis=0)
            np.testing.assert_allclose(avg,[a['contrasts'][title+'avg']for a in r],atol=1e-6)
            cov[title]={s:ci(x[:64].reshape(-1,2)) for s,x in cells.items()}
        for title in ['pBgB','pBg0','p0gB','syn','foil','random','same']:
            for part,idx in [('new',range(32)),('old',range(32,48))]:
                a=summaries[k][part]
                actual=[]
                for i in idx:
                    v=r[i*2:i*2+2]
                    if all(x['greedy']['clean']['code']=='S'for x in v):
                        for x in v:
                            if x['greedy']['p0g0']['code']=='W' and x['greedy'][title]['code']=='S':actual.append(x['prompt']['i'])
                assert actual==a['arms'][title]['rescued']
        _,g,y,eu=effects(k)
        g,y,eu=g[:64],y[:64],eu[:64]
        win=(g*y>0).astype(float)
        bias=dict(positive=int((y>0).sum()),negative=int((y<0).sum()),euclidPositive=int((eu>0).sum()),
          right=int(win.sum()),n=int(y.size),vsAlwaysPlus=ci((win-(y>0)).reshape(32,-1)),
          vsAlwaysMinus=ci((win-(y<0)).reshape(32,-1)))
        write(R/(k+'_sign.json'),bias)
        out[k]=cov
        print(k,{j:sum(x[0]>0 for x in cell.values())for j,cell in cov.items()})
    write(R/'backgrounds.json',out)
if __name__=='__main__':check()
