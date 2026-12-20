"""Check name identity independently of an apparently faithful V intervention."""
from p4489_small import *
import p4489_rank as rank,p4489_effect as effect
ROOT=BASE/'identity';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='cf9b7c452fcb0e58f1821eaf01e5b125bf1d2fafac054653969c9e45bc13a5d2'
def prior():effect.prior();checkmod(effect,PAR)
def design():
    return protocol(__file__,'identity','排除同色近邻误配与首选平手',
        '若物名端 MLP 承载可识别的个体，其跨名称位置特征和干预响应应能分别识别同属近邻。',
        '在相同词元前缀取两头的 MLP 来源均值。对学名和俗名分别排序再配对，另查 170 种双向检索和两问法共同的正确率。',
        'Exposed post-analysis. Primary independent prefix features = mean over natural name tokens of '
        'the two V projections attributable to MLP, dev centered then unit norm. Compare mean V, '
        'embedding and character trigrams. Joint assignment 2x2 in genus by sum of cosines. Require '
        'accuracy >=.75 and advantage >=.10 lower>0 over spelling and embedding both frames. '
        'Require same on centered 11-color response to direct MLP removal (flower and fruit concatenated) '
        'for functional specificity. Also separately 170-candidate reciprocal retrieval and ranking, '
        'stable 21 genera, single weights, baseline top2 ties and small margins <=.25 diagnostics. '
        'No use as standalone editing evidence. 4000 family bootstrap seed4475. CPU 900s.',
        dict(effect=PAR),['p4489_rank.py','p4489_effect.py'])
def run(q,s):save(D/'source.json',dict(parent=PAR,grid=digest(q)))
def features(q):
    keep,ix,si,pos=slots(q);n=al.parts(q)[1][keep]
    def agg(z):
        x=np.zeros((len(keep),z.shape[1]));np.add.at(x,si,z)
        return (x/n[:,None])[ix]
    vals={}
    for l in HEAD:
        a=np.load(span.D/f'b{l}.npz');p=a['pieces'].astype(float)
        for k,v in [('V',f64(a['raw'])),('mlp',p[2::2].sum(0)),('att',p[1::2].sum(0)),
                    ('early',p[4]),('late',p[8]),('embed_path',p[0])]:
            vals.setdefault(k,[]).append(agg(v))
    for k,v in vals.items():yield k,np.concatenate(v,1)
    for k,v in al.features(q):
        if k in ['embed','spell','mean15','meanV']:yield k,v
def match(x,rows):
    # x is genus, species, name form, features. Use independent alphabetic orders on the two sides.
    u,v=x[:,:,0].reshape(170,-1),x[:,:,1].reshape(170,-1)
    words=np.array([r['noun'].casefold() for r in rows]).reshape(85,2,2,2)[:,0].reshape(170,2)
    P,Q=[np.argsort(w,kind='stable') for w in words.T]
    S=u[P]@v[Q].T
    same=(P[:,None]==Q[None])
    a=np.zeros((85,2,2));hits=np.zeros(85);gap=np.zeros(85)
    for j in range(85):
        pi=np.where(P//2==j)[0];qi=np.where(Q//2==j)[0]
        block=S[np.ix_(pi,qi)];label=same[np.ix_(pi,qi)]
        a[j]=block;g=block.trace()-block[0,1]-block[1,0]
        gap[j]=g if label[0,0] else -g
        hits[j]=.5 if abs(g)<1e-12 else float(gap[j]>0)
    # tie-safe reciprocal top 1. Require strictly unique maximum.
    rows_ok=((S>=S.max(1,keepdims=True)-1e-12).sum(1)==1)
    cols_ok=((S>=S.max(0,keepdims=True)-1e-12).sum(0)==1)
    mutual=same&(S==S.max(1,keepdims=True))&(S==S.max(0,keepdims=True))&rows_ok[:,None]&cols_ok[None,:]
    return hits,int(mutual.sum()),gap
@threadpool_limits.wrap(limits=4)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    log('load',0,4)
    f=fam(q);x=np.load(effect.D/'scores.npy')
    pick=b.color(x.reshape(-1,16),q).reshape(-1,effect.L)
    raw=center(x);responses={k:raw[:,0]-raw[:,effect.idx(k)] for k in ['mlp','v','end','rest','row','coord','scalar']}
    truth=np.array([r['gold'] if r['field']=='flower' else -2 for r in q['cases'][DEV:]])
    stable=(truth==pick[:,0]).reshape(2,85,2,2,2)[:,:,0].all((0,2,3))
    need(stable.sum()==21,'stable')
    data={};out={};tab=[];summary=[]
    for k,a in features(q):
        need(np.array_equal(a,a[np.arange(TOTAL)^4]),'prefix')
        data[k]=pair.unit(a-a[:DEV].mean(0))
    need(np.allclose(data['meanV'],data['V'],atol=1e-10),'packed')
    log('features',1,4)
    for i,(name,sel) in enumerate(panels()):
        ii=slice(i*HOLD,(i+1)*HOLD);rows=q['cases'][sel]
        vals={k:v[sel].reshape(85,2,2,2,-1)[:,0] for k,v in data.items()}
        for k,u in responses.items():
            z=pair.unit(u[ii].reshape(85,2,2,2,11).transpose(0,2,3,1,4).reshape(85,2,2,22))
            vals['response_'+k]=z
        scores={k:match(v,rows) for k,v in vals.items()}
        result={};quality={}
        for k,(hits,mutual,gap) in scores.items():
            gains={t:ratio(hits-scores[t][0],np.ones(len(f)),f) for t in ['embed','spell','V']}
            result[k]=dict(correct=float(hits.sum()),stable=float(hits[stable].sum()),mutual=mutual,
                rate=ratio(hits,np.ones(len(f)),f),gains=gains,
                passed=bool(hits.mean()>=.75 and all(gains[t][0]>=.1 and gains[t][1]>0 for t in ['embed','spell'])))
        for j in range(85):
            tab.append(dict(frame=name,genus=rows[j*8]['genus'],family=str(f[j]),stable=int(stable[j]),
                         **{k:float(a[0][j]) for k,a in scores.items()}))
        for j,k in enumerate(effect.ARMS):
            change=pick[ii,j]!=pick[ii,0];margin=x[ii,0,13]-x[ii,0,14]
            detail=dict(frame=name,arm=k,flips=int(change.sum()),ties=int((change&(margin==0)).sum()),
                    small=int((change&(margin<=.25)).sum()),noncolor=int((change&((pick[ii,0]<0)|(pick[ii,j]<0))).sum()),
                    colors=int((change&(pick[ii,0]>=0)&(pick[ii,j]>=0)).sum()),large=int((change&(margin>1)).sum()))
            quality[k]=detail;summary.append(detail)
        out[name]=dict(match=result,quality=quality);log(name,2+i,4)
    log('end',4,4)
    return out,tab,summary
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
