"""Source-level tests before propagating to final answer, including mistaken estimates on identical tokens."""
from p4543_effects import *
N=['deltaZ','embedding','naturalZ','pinnedZ','gateLinear','upLinear','sumLinear','vChange']
def run(d,store):
    X,raw,ix,u,j,ids,end,diff,same,tok=layout42();m=X['meta'];root=D/sys.argv[1]/'local'
    z=np.load(root/'units.npz');rows=[];coverage=[];examples=[]
    row=z['row'];pos=z['pos']
    require(np.array_equal(np.where(diff|same),np.stack([row,pos])),'positions')
    flag=diff[row,pos];visible=np.cumsum(diff,axis=1)[row,pos]>0
    first=diff.argmax(1)[row]==pos
    pred=z['picked'];oracle=z['oracle'];act=z['trueTop'];na=z['onPred'];pv=z['predictTop']
    require(np.all(pv[~flag]==0),'identical embedding prediction')
    fit=np.load(D/'rank/local/fixed.npz');fixed=fit['pick'][:256]
    ranks=np.empty(17408,dtype='int');ranks[fit['pick']]=np.arange(17408)
    common=np.zeros(len(row));shared=np.zeros(len(row))
    for s in np.array_split(np.arange(len(row)),64):
        a=np.zeros((len(s),17408),bool);a[np.arange(len(s))[:,None],oracle[s]]=True
        common[s]=a[np.arange(len(s))[:,None],pred[s]].sum(1)
        shared[s]=(ranks[oracle[s]]<256).sum(1)
    source=np.concatenate([z['metrics'].astype(float),z['mlp'].astype(float)],1)
    regions={'all':np.ones(len(row),bool),'first':first,'changed':flag,'later':visible&~flag}
    def pool(a,index):
        out=np.zeros((3000,*a.shape[1:]),float);np.add.at(out,row[index],a[index]);return out
    vals=pool(np.stack([common/256,shared/256,sq(na),sq(act),np.ones(len(row))],1),flag)
    names=N+ARMS[6:]
    for area,idx in regions.items():
        measures=pool(source,idx)
        for base,ab,agg in cohorts(m,ix,raw):
            if area!='all'and base['reg']==0:continue
            if area=='later'and base['reg']==1 and base['pool']=='same':continue
            stats=measures[ab].mean(1)
            for i,tag in enumerate(names):
                if area=='later'and tag=='vChange':continue
                err,e,power,align=stats[:,i].T
                if not (agg([e])>0).all():continue
                r=dict(**base,region=area,arm=tag)
                ratios(r,agg,R=(e-err,e),signed=(align,e),power=(power,e))
                rows.append(r)
            if area=='all':
                a,b,c,e,n=vals[ab].mean(1).T
                q=np.unique(ab.ravel())
                sel=np.isin(row,q)&flag
                src_ids=tok[row[sel]^1,pos[sel]];dst_ids=tok[row[sel],pos[sel]]
                codes=np.stack([src_ids,dst_ids],1)
                cnt=np.bincount(pred[sel].ravel(),minlength=17408)
                r=dict(**base,positions=int(sel.sum()),uniquePairs=len(np.unique(codes,axis=0)),distinctUnits=int((cnt>0).sum()),
                    mostCommonUnit=int(cnt.argmax()),mostCommonRate=float(cnt.max()/sel.sum()),effectiveCount=float(cnt.sum()**2/sq(cnt)))
                ratios(r,agg,adaptive=(a,n),static=(b,n),selectedZ=(c,e))
                coverage.append(r)
    for k in np.flatnonzero((ids[row]==1010)&(ids[row^1]==4458)&flag):
        examples.append(dict(qid=ids[row[k]],pos=pos[k],donor=tok[row[k]^1,pos[k]],recipient=tok[row[k],pos[k]],
          matched=int(common[k]),fixed=int(shared[k]),predIDs=' '.join(map(str,pred[k,:12])),trueIDs=' '.join(map(str,oracle[k,:12]))))
    for key,x in [('unit',rows),('coverage',coverage),('positions',examples)]:check41(d,key+'.csv',x,store)
    print(coverage[0],flush=True)
if __name__=='__main__':
    calc(protocol('unit',dict(**SCOPE,metrics='z coordinates, MLP output delta recovery, token overlap averaged within pairs across changed positions. selectedZ ratio of squared z over predicted vs down-weighted oracle supports, not an optimality bound.'),['unit','effects'],[sys.argv[1]]),run)
