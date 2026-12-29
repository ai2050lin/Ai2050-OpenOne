"""Decompose pre-RMS signs: natural traces, paired transitions and causal NR re-routing."""
from p4734_panel import *
def go(tag):
    d=R/tag;doc=read(R/f'{tag}.json');rows=doc['rows']
    u=np.load(d/'map.npz');H=u['H'].astype(float)[:,:,:,3:];M=u['M'].astype(float)[:,:,3:]
    T=u['T'].astype(float)[:,:,:,:,3:];emb=u['emb'].astype(float)[:,3:]
    a=H.sum(2);z=u['gu'].astype(float)[:,:,3:]
    # Every block up through the attention addition, no target MLP contribution.
    m=np.concatenate([M,np.zeros_like(M[:1])])
    partial=np.concatenate([emb[None],emb[None]+np.cumsum(a+m,0)])
    assert np.max(abs(partial[-1]/u['rms'][0]-z[0]))<.01
    def coeff(x,y):
        return ((x*y).sum(-2)/(y*y).sum(-2)).tolist()
    def component(x):
        return np.stack([x0 for x0 in x])
    rec=dict()
    b=np.arange(len(rows))
    for k,sel in [('plant',b<740),('object',(b>=740)&(b<1048)),('food',(b>=1048)&(b<1176))]:
        B=b[sel]
        def flip(v,w):return (v*w<0).sum(-2).tolist()
        total=partial[-1,B]
        sources=component([emb[B],a[:,B].sum(0),m[:,B].sum(0)])
        direct=[coeff(v,total) for v in sources]
        centered=[coeff(v-v.mean(0),total-total.mean(0)) for v in sources]
        # NR mutation comparison in numerator coordinates; the denominator is always positive.
        A=(T[:,0,0]-T[:,0,3]).sum(0)[B];L=(T[:,1,0]-T[:,1,3]).sum(0)[B]
        changes=total-z[3,B]*u['rms'][3,B]
        assert np.max(abs(A+L-changes)/u['rms'][0,B])<.01
        q=dict(n=len(B),sum_shares=direct,individual_shares=centered,NR_att=coeff(A,changes),NR_mlp=coeff(L,changes),
            flip_NR=flip(z[0,B],z[3,B]),flip_MLPlock=flip(z[0,B],z[6,B]),flip_N=flip(z[0,B],z[1,B]),flip_R=flip(z[0,B],z[2,B]),flip_ctrl=flip(z[0,B],z[4,B]),flip_bg=flip(z[0,B],z[5,B]),
            flip_MLP_vs_NR=flip(z[3,B],z[6,B]),sweep=flip(partial[:,B],total))
        if k=='plant':
            left=b[:740:2];right=left+1
            same=np.array([len(rows[l]['N'])==len(rows[l+1]['N']) and len(rows[l]['ids'])==len(rows[l+1]['ids']) for l in left])
            x=left[same];y=right[same]
            for i,j in zip(x,y):
                r,v=rows[i],rows[j]
                assert r['N']==v['N']and all(s==t for k,(s,t) in enumerate(zip(r['ids'],v['ids']))if k not in r['N'])
            dff=partial[-1,x]-partial[-1,y]
            q['same_len']=dict(pairs=len(x),switch=flip(partial[-1,x],partial[-1,y]),att=coeff((a[:,x]-a[:,y]).sum(0),dff),mlp=coeff((m[:,x]-m[:,y]).sum(0),dff))
        rec[k]=q
    with (R/f'{tag}_up.csv').open('w',encoding='utf8',newline='')as h:
        w=csv.writer(h);w.writerow(['B','kind','index','unit','direct_rms','centered_share','selected'])
        y=z[0,:740];y=y-y.mean(0)
        for k in range(len(H)):
            for i in range(H.shape[2]+1):
                x=H[k,:740,i] if i<H.shape[2] else m[k,:740]
                x=x/u['rms'][0,:740]
                for j,v in enumerate(coeff(x-x.mean(0),y)):
                    w.writerow([k,'head'if i<H.shape[2]else 'MLP',i if i<H.shape[2]else '',doc['units'][j],float(np.sqrt((x[:,j]**2).mean())),v,int(k>=14 and i==u['chosen'][k,0])])
    write(R/f'{tag}_sources.json',rec)
    print(tag,rec['plant']['same_len'])
    for k,v in rec.items():print(k,'centered',np.round(v['individual_shares'],3).tolist(),'NR att',np.round(v['NR_att'],3),'N/R/NR/lock/ctrl',*[v['flip_'+s]for s in ('N','R','NR','MLPlock','ctrl')])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:go(tag)
