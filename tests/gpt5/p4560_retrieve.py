"""Remove access to test-set centroids. Source and destination means from other plant families only."""
from p4560_measure import *
from p4560_kernel import ridge,gram
def norm(v):
    return v/np.linalg.norm(v,axis=1,keepdims=True).clip(min=1.e-13)
def run(d,store):
    a,r,ix=bank();q,m,h=nowcase();k=field('kernel');fold=k['fold']
    tax=np.array([v['genus']for v in a]);gold=np.array([v['gold']for v in a])
    within=(tax[:,None]==tax[None,:])&(gold[:,None]==gold[None,:])
    entire=fold[:,None]==fold[None,:]
    require(not (within&~entire).any(),'families')
    length=np.array([v['pos'][6]-18 for v in r]).reshape(-1,4)
    hits={};chances={};ranks={};records60=[];members=[]
    # Opposite form AND opposite prefix j xor 3. No group statistics in scoring.
    for l in (0,8,12,16,20):
        arr=np.load(SRC59/'retest/local/names0.npy',mmap_mode='r')[ix]if l==0 else pool(l)
        for side in range(2 if l else 1):
            x=arr[:,side].astype(float).reshape(334,4,-1)
            tag='B0'if l==0 else ('F'if side==0 else 'E')+str(l)
            result=defaultdict(list);rank=defaultdict(list)
            for j in range(4):
                src=norm(x[:,j]);dst=norm(x[:,j^3])
                pred=ridge(src@src.T,fold)@dst
                mean=k['w'][0,j].astype(float)
                mu=mean@dst
                native=src@dst.T
                centered=norm(src-mean@src)@norm(dst-mu).T
                mapped=norm(pred-mu)@norm(dst-mu).T
                close=-np.abs(length[:,j,None]-length[None,:,j^3])
                for space,legal in [('near',within),('fold',entire)]:
                    chances[space]=1./legal.sum(1)
                    for name,W in [('native',native),('other',centered),('fit',mapped),('length',close)]:
                        gap=np.where(legal,W-W.diagonal()[:,None],-np.inf)
                        ties=(abs(gap)<1.e-7).sum(1)
                        best=(gap.max(1)<1.e-7)/ties
                        result[space+'_'+name].append(best)
                        rank[space+'_'+name].append(1+(gap>=1.e-7).sum(1)+.5*(ties-1))
            for label,v in result.items():
                hits[tag+'_'+label]=np.stack(v,1)
                ranks[tag+'_'+label]=np.stack(rank[label],1)
            require(np.array_equal(hits[tag+'_near_native'][h['pool']],m[tag+'top'][:,0].transpose(0,2,1).reshape(334,4)[h['pool']]),'reference')
    for tag,v in hits.items():
        layer,space,name=tag.split('_')
        u=v.mean(1);other=hits[tag.replace('F','E')].mean(1)
        for sample,mask in [('all',h['pool']),('strict',h['strict']),('known',k['good']&h['pool'])]:
            for meta,i,agg in records(a,mask):
                records60.append(add(dict(**meta,layer=layer,space=space,method=name,sample=sample),agg,
                   dict(hit=u[i],chance=chances[space][i],overChance=u[i]-chances[space][i],all4=(v[i]==1).all(1),
                     vsEmb=u[i]-hits['B0_'+space+'_'+name][i].mean(1),vsCut=u[i]-other[i],
                     vsNative=u[i]-hits[layer+'_'+space+'_native'][i].mean(1),
                     vsLength=u[i]-hits[layer+'_'+space+'_length'][i].mean(1)),{}))
    for j in np.flatnonzero(h['pool']):
        for space in ['near','fold']:
            for name in ['native','other','fit']:
                u=np.stack([hits['F'+str(l)+'_'+space+'_'+name][j]for l in [8,12,16,20]])
                v=np.stack([hits['E'+str(l)+'_'+space+'_'+name][j]for l in [8,12,16,20]])
                members.append(dict(code=a[j]['code'],gold=gold[j],family=a[j]['family'],space=space,method=name,
                    candidates=int(round(1/chances[space][j])),strict=h['strict'][j],oldStable=k['stable'][j],
                    F=int((u==1).sum()),E=int((v==1).sum()),B=int((hits['B0_'+space+'_'+name][j]==1).sum()),
                    h16=u[2].tolist(),h20=u[3].tolist(),known=k['good'][j]))
    report(d,store,dict(summary=records60,members=members))
    pack(d,'field.npz',dict(**hits,**{'rank_'+k:v for k,v in ranks.items()}),store)
if __name__=='__main__':
    spec=dict(SPEC,method='Post-P4559 followup. At hs0/8/12/16/20 take native unit name sums; for each opposite form and opposite frame rank by native cosine, mean-subtracted cosine (same register and focus mean in other folds), or KRR supervised transfer fitted only using other folds. Fixed ridge .1. Same-hue genus subset near and all species in test fold. Centering and prediction never consult held family, labels or candidate mean. Scores potential retrieval only. Compare strict 42 at hs16 AND hs20 with chance, cut, length, B0; require all lower bounds positive for new hit. Also report 16/16 stable intersection, no re-selection of thresholds.')
    calc(protocol('retrieve',spec,['retrieve','measure','kernel'],['kernel','early']),run)
