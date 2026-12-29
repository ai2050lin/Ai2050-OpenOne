"""Registered comparisons plus vector, counterfactual and behavior diagnostics."""
from p4748_predict import *
from p4747_score import fate,mse,check_phase
def sq(x):return np.einsum('ijk,ijk->j',x,x,dtype=float)
def metrics(k):
    d=R/k
    y=np.load(prior/k/'energy.npz')['changes']
    raw,block=y[::2],y[1::2]
    co=np.stack([others(v) for v in raw])
    m,e,c,i,z=np.load(d/'pred.npy',mmap_mode='r')
    x=c+i
    au=dict(raw0=sq(raw-m),embed=sq(raw-e),raw=sq(raw-x),co0=sq(co-m),co=sq(co-c),ind0=sq(raw-co),ind=sq(raw-co-i),
        shift0=sq(raw-block),shift=sq((raw-block)-(x-z)),predict=sq(x-z),peer=sq(raw-c-i[:,np.arange(N)^4]))
    rows=read(prev/(k+'.json'))['rows'][:N]
    single=np.array([len(r['N'])==1 for r in rows])
    # paired rows with identical question and color. Differences independent of common reference.
    w=np.arange(N)^4
    au.update(pair0=sq(raw-raw[:,w]),pair=sq(raw-raw[:,w]-x+x[:,w]),pairEmb=sq(raw-raw[:,w]-e+e[:,w]),
              pairC=sq(raw-raw[:,w]-c+c[:,w]),pairI=sq(raw-raw[:,w]-i+i[:,w]))
    np.savez(R/(k+'_loss.npz'),**au,single=single)
    print(k,'single',single.sum(),np.sqrt(au['predict'][single].mean()),'raw,emb,co,ind,change,pair',np.round([1-au[q].sum()/au[g].sum() for q,g in [('raw','raw0'),('embed','raw0'),('co','co0'),('ind','ind0'),('shift','shift0'),('pair','pair0')]],5),flush=True)
def bootstrap(terms):
    a=np.stack(list(terms.values()),axis=1).reshape(384,8,-1).mean(1)
    rng=np.random.default_rng(4748)
    b=np.concatenate([a[rng.integers(384,size=(200,384))].mean(1)for _ in range(50)])
    return dict(zip(terms,np.stack([a.mean(0),*np.quantile(b,[.025/12,1-.025/12],axis=0),(a>0).sum(0)],axis=1).tolist()))
def main(k):
    a=np.load(R/(k+'_loss.npz'));d=R/k
    doc=read(prev/(k+'.json'));rows=doc['rows'][:N]
    names=read(d/'arms.json')['chain'];s=np.load(d/'chain.npz');y=s['logits'][:,:,:11].astype(float)
    e=mse(y);lab=np.array([r['gold']for r in rows]);hit=y.argmax(2)==lab
    top=s['tokens'][:,:,0]==np.array(doc['cols'])[lab,0]
    x=center(y);risk=(~hit[9])&hit[0];good=hit[0]&hit[9]
    terms=dict(raw=a['raw0']-a['raw'],co=a['co0']-a['co'],ind=a['ind0']-a['ind'],embedding=a['embed']-a['raw'],
        restore=e[11]-e[10],damage=e[2]-e[1],
        mean=e[12]-e[15],embed=e[13]-e[15],common=e[14]-e[15],shuffle=e[16]-e[15],blocked=e[9]-e[15],
        XZ=e[17]-e[15],change=a['shift0']-a['shift'])
    stats=bootstrap(terms)
    passed=[bool((part[:,1]>0).all())for part in np.split(np.array(list(stats.values())),[4,6,11])]
    # Interventional contrasts of vectors, before squaring. Projections and nonadditivity.
    v=x[11]-x[1]
    paths={'S':x[4]-x[1],'C':x[7]-x[1],'W':x[2]-x[1],
           'SC':x[10]-x[7]-x[4]+x[1],'SW':x[5]-x[4]-x[2]+x[1],
           'CW':x[8]-x[7]-x[2]+x[1],'SCW':x[11]-x[10]-x[8]-x[5]+x[7]+x[4]+x[2]-x[1]}
    assert abs(sum(paths.values())-v).max()<1e-7
    paths.update(freeS=x[3]-x[0],freeC=x[6]-x[0],freeSC=x[9]-x[6]-x[3]+x[0],Wlate=x[11]-x[10],SClate=x[11]-x[2])
    def sub(mask):
        vals={name:a[name][mask].mean()for name in a.files if name!='single'}
        def skill(n,r):return 1-vals[n]/vals[r] if vals[r]>1e-6 else None
        skillset={name:skill(name,b)for name,b in [('raw','raw0'),('embed','raw0'),('co','co0'),('ind','ind0'),('shift','shift0'),('peer','raw0'),('pair','pair0'),('pairEmb','pair0'),('pairC','pair0'),('pairI','pair0')]}
        den=np.sum(v[mask]**2)
        path={q:[float((v[mask]*z[mask]).sum()/den),float((z[mask]**2).sum()/den)]for q,z in paths.items()} if den>1e-4 else {}
        E=e[:,mask].mean(1)
        both=[E[10]/E[11],np.mean(2*((x[2,mask]-x[11,mask])**2).sum(-1)/10)/E[11]]if E[11]>1e-8 else []
        return dict(n=int(mask.sum()),skill=skillset,loss=vals,E=E.tolist(),KL=s['kl'][:,mask].mean(1).tolist(),paths=path,residual=both,
            candidate=fate(hit,9,mask),full=fate(top,9,mask),protected=int((mask&good).sum()),reverseLoss=(hit[0,mask]&~hit[2,mask]).sum().item())
    plant=np.array([r['domain']=='plant' for r in rows])
    q=np.load(prior/k/'computed.npz')['mask']
    sets=dict(main=np.ones(N,bool),single=a['single'],multi=~a['single'],clean=q,plant=plant,daily=~plant,original=hit[0],lost=risk)
    sets.update({'fold'+str(f):np.arange(N)//8%4==f for f in range(4)})
    out={p:sub(g)for p,g in sets.items()if g.any()}
    write(R/(k+'_chain.json'),dict(arms=names,tests=stats,passed=passed,sets=out,power=check_phase(.2,384,1,.05/12)))
    np.savez(R/(k+'_rows.npz'),E=e,lab=lab,hit=hit,top=top,choice=y.argmax(2),**sets)
    print(k,passed,'E',np.round(out['main']['E'],4),'residual',out['main']['residual'],flush=True)
if __name__=='__main__':
    for k in MODELS if len(sys.argv)<3 else sys.argv[2:]:
        if sys.argv[1]=='early':metrics(k)
        else:main(k)
