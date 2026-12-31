"""Post-freeze descriptive controls. Cannot promote a failed primary gate."""
from p4765_score import *
def follow(t):
    f=t.f;out={};p=t.pairs
    if t.q:
        z=t.raw['34'];v=dict(np.load(t.d/'sources.npz'));scale=v.pop('B34_scale')
        out['role']={};out['signs']={}
        for name in ['original','final']:
            u=np.flatnonzero((t.role==name)&t.good&t.hit[:,0])
            if len(u):out['role'][name]=t.panel(u,unit=True)
        for j,name in enumerate(t.units):
            out['signs'][name]={}
            for task in ['color','natural','word']:
                y=z['up'][0,:,j];a=t.good&(t.task==task)&t.hit[:,0]
                rec=out['signs'][name][task]={}
                for side,cond in [('positive',y>0),('negative',y<0)]:
                    u=a&cond
                    if not u.any():continue
                    pieces={label:float((x[u,j]*scale[u,0]).mean()) for label,x in v.items()}
                    signlog={}
                    val=(v['entry'][u,j]*scale[u,0]).copy()
                    for l in range(29,35):
                        for part in (['attention','mlp']if l<34 else['attention']):
                            key=f'B{l}_{part}';old=val
                            val=old+v[key][u,j]*scale[u,0]
                            signlog[key]=dict(agree=int((val*y[u]>0).sum()),flips=int((old*val<0).sum()))
                    rec[side]=dict(n=int(u.sum()),mean=float(y[u].mean()),entryAgree=int((v['entry'][u,j]*y[u]>0).sum()),
                       pieces=pieces,partial=signlog,gateNeg=int((z['gate'][0,u,j]<0).sum()),individualOff=float(t.m['u'+str(j)][u].mean()))
        u=np.flatnonzero((t.role=='original')&t.good)
        u=u[t.good[u+1]&t.hit[u,0]&t.hit[u+1,0]]
        out['crossRole']=dict(n=len(u),upFlip=(z['up'][0,u]*z['up'][0,u+1]<0).sum(0).tolist(),gateFlip=(z['gate'][0,u]*z['gate'][0,u+1]<0).sum(0).tolist())
    if t.k=='glm':
        out['rivals']={}
        for side,u in zip(['hit','miss'],p['natural'].T):
            if not len(u):continue
            g=f['lp'].astype(float)-f['alt']
            q=f['rank'][u,0]
            out['rivals'][side]=recs={}
            for j,k in enumerate(t.arms):
                y=t.win[u,j]
                recs[k]=dict(n=len(u),entropyDown=int((t.f['entropy'][u,j]<t.f['entropy'][u,0]).sum()),gapUp=int((g[u,j]>g[u,0]).sum()),
                   hit=int(t.hit[u,j].sum()),baseRank=int(np.median(q)),rank=int(np.median(f['rank'][u,j])),
                   rankImproved=int((f['rank'][u,j]<q).sum()),rankLost=int((f['rank'][u,j]>q).sum()),
                   leaderGain=float((f['lp'][u,j]-f['lp'][u,0]).mean()),secondGain=float((f['alt'][u,j]-f['alt'][u,0]).mean()),
                   gap=float((g[u,j]-g[u,0]).mean()),second=int((y==t.runner[u]).sum()),
                   other=int(((y!=t.base[u])&(y!=t.runner[u])).sum()))
    if t.k=='llama':
        out['roles']={};out['matches']={}
        for j in range(3):
            u=np.flatnonzero((t.frame==j)&(t.role=='Copy')&t.good)
            u=u[t.good[u+1]]
            out['roles'][str(j)]=items={}
            for a,k in enumerate(t.arms):
                x=t.win[u,a];y=t.win[u+1,a];target=t.ref[u];other=t.ref[u+1]
                rec={}
                for typ,w in [('Copy',x),('Synonym',y)]:
                    rec[typ]={'copied':int((w==target).sum()),'synonym':int((w==other).sum())}
                    for token in [':',' a',' "'," '",'.']:
                        rec[typ][token]=sum(t.token(i)==token for i in w)
                    rec[typ]['other']=int(((w!=target)&(w!=other)).sum())
                items[k]=dict(n=len(u),both=int(((x==target)&(y==other)).sum()),unchanged=int((x==y).sum()),
                    forceBoth=int(((t.margin[u,a]>0)&(t.margin[u+1,a]>0)).sum()),detail=rec)
        u,v=p['wordRole'].T
        groups=np.array(['content'if t.base[i]in (t.ref[i],t.alt[i])else 'a'if t.token(t.base[i])==' a'else 'punct'if not t.token(t.base[i]).strip().isalnum() else 'other'for i in u])
        for g in sorted(set(groups)):
            mask=groups==g
            out['matches'][g]=dict(n=int(mask.sum()),byFrame=Counter(map(str,t.frame[u[mask]])),
                 effect=estimates({a:t.m[a][u[mask]]-t.m[a][v[mask]]for a in ('copy','copyCtrl')},t.cl[u[mask]]))
    write(R/f'{t.k}_diagnostics.json',out)
    return out
if __name__=='__main__':
    for k in sys.argv[1:]or MODELS:follow(Atlas(k))
