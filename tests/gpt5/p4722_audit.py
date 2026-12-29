"""Independent pairwise margins, group membership and alias tests on native stored scores."""
from p4722_score import *
from p4722_predict import form
def assess(tag):
    folder=R/tag
    assert read(folder/'plan.json')['seal']==sha(R/'seal.json')
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h
    assert read(R/f'{tag}.json')==doc(tag,pairs)
    scores=np.load(folder/'test.npz')
    bh=np.load(folder/'behavior.npz')
    meta=read(folder/'summary.json')
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    def name(x):return set(tok.encode(x,add_special_tokens=False).ids)
    clean=np.array([p['dual'] and not(set.union(*[name(x['n'])for x in p['pair']]) & set.union(*[name(x['alias']) for x in p['pair']]))for p in pairs])
    _,L=form(tag)
    assert np.array_equal(scores['idx'],bh['index'][ids,0,:,validset.astype(int),:])
    def relation(a):
        norms=np.linalg.norm(a,axis=-1,keepdims=True)
        u=a/np.maximum(norms,1e-20)
        return u@u.transpose(0,2,1)
    checks={}
    focus=next(i for i,p in enumerate(pairs) if p['g']=='Senecio')
    for k in [int(f[6:])for f in scores.files if f.startswith('scores')]:
        v=scores[f'scores{k}'].astype(float)
        assert np.isfinite(v).all()
        group=np.load(folder/f'groups{k}.npz');z=np.load(folder/f'z{k}.npy',mmap_mode='r')
        ranking=(abs(z[dev,0].astype(float)-z[dev,1])*.5).mean(0)*group['weights']
        G=group['ids']
        for l in range(4):
            assert set(np.argsort(-ranking[l])[:128])==set(G[l])
            assert np.array_equal(z[...,G[l]],group['response'][l])
        err=np.max(abs(relation(z[:,0]-z[:,1])-scores['branch'][k,1]))
        assert err<.0001
        S=np.load(folder/f'square{k}.npy')
        audit=np.zeros_like(S)
        for j,(lo,hi) in enumerate(ranges):
            a,b=np.triu_indices(hi-lo,1)
            t=v[:,:,:,j,lo:hi]
            d=t[:,:,0]-t[:,:,1]
            d=d[...,a]-d[...,b]
            for i in range(4):
                st=1+7*i
                audit[:,:,i,j]=np.square(d[st:st+7]-d[:1]).sum(-1)/(hi-lo)
        assert np.max(abs(S-audit))<1e-7
        q=1-audit[1,test].sum(0)/audit[0,test].sum(0)
        assert np.max(abs(q-np.array(meta[str(k)]['recovery'][1])))<1e-7
        masks={'same_len':(L==0)&validset,'diff_len':(L!=0)&validset,'US':np.array([p['kind']!='A' for p in pairs])&validset,
               'AU':np.array([p['kind']=='A' for p in pairs])&validset,
               'sameFlowerDual':dual&validset&(bh['flags'][:,0]==1),
               'sameFlowerClean':clean&validset&(bh['flags'][:,0]==1),
               'seasonDistinct':validset&(bh['flags'][:,3]==2)}
        result={}
        def recover(x):
            if not x.any():return
            agg=audit[:,x].sum(1)
            rec=1-agg/agg[0]
            return dict(n=count(x),cross=rec[:,off].mean(1).tolist(),mean=rec.mean((1,2)).tolist(),flower_to_season=rec[:,0,3].tolist())
        for a,x in masks.items():result[a]=recover(x)
        target=v[[0,1,2,3,4,5,6,7],focus,:,3,13:]
        restoration=margins(v[[0,1,2,3,4,5,6,7],focus,:,3],pairs[focus],3)
        root=np.load(folder/f'h{k}.npz')
        from_name=diff(root['name'].reshape(len(pairs),2,-1))
        Z=z[:,0]-z[:,1]
        norms=np.linalg.norm(Z,axis=-1)
        overlap=np.array([[len(set(g)&set(h)) for g in G]for h in G])
        aliases=masks['sameFlowerDual']
        rng=np.random.default_rng(4722)
        a=S[3,aliases].mean((1,2));b=S[4,aliases].mean((1,2))
        advantage=b-a
        scope=dict(n=len(a),mean=float(advantage.mean()),ci=np.quantile(rng.choice(advantage,(5000,len(a))).mean(1),[.025,.975]).tolist())
        checks[str(k)]=dict(max_error=float(np.max(abs(S-audit))),z_error=float(err),profile=result,
          overlap=overlap.tolist(),alias=scope,example=target.tolist(),season_margin=restoration.tolist(),idx=G[0,:10].tolist(),
          group_norm_median=np.median(group['lengths'][:,test],axis=(1,2,3)).tolist())
        print(tag,k,'same',round(result['same_len']['cross'][1],4),'diff',round(result['diff_len']['cross'][1],4),'alias',scope,'Senecio',restoration.round(3))
    write(folder/'independent.json',checks)
if __name__=='__main__':
    assert pairs==roster()
    for tag in sys.argv[1:]or MODELS:assess(tag)
