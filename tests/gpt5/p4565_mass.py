"""Check whether normalized overlap can misidentify changes in name attention."""
from p4565_base import *
def run():
    dest=D/'mass'
    check_write(D,4*2**20);dest.mkdir()
    f=OLD/'view/local/route.npy'
    check(f,jsonread(f.parent/'index.json')['files'][f.name])
    design=dict(time=clock(),script=sha(Path(__file__)),balance=sha(D/'balance/index.json'),
        purpose='Post-hoc B12 query only. Observed H3 raw shift and much smaller H17 change. Compare absolute mass by order, signed paired minima on normalized shares and renormalization excluding H3. A large change in share alone is not stronger raw retrieval. No intervention or causal claim. All 40 heads, no selection on benchmark truth.',
        panel='Six part panels, both templates averaged within owner. NP minus PN. Missing omitted. 2000 draws resampling owners. Also report distance from final query to name end. Reused panels. No scan inference.')
    save(dest/'design.json',design)
    data=jsonread(OUT/'groups.json')
    X=np.load(f,mmap_mode='r')[:,12,1,:,0].astype('f8')
    dist=np.array([r['pos'][7]-r['pos'][5] for r in data['rows']])
    def contributions(val):
        s=val**2
        s/=s.sum(-1,keepdims=True)
        return (np.minimum(s[:,:,0],s[:,:,1])-np.minimum(s[:,:,2],s[:,:,3])).mean(1).mean(0)
    tab={}
    for i,g in enumerate(data['groups'][:6]):
        ids=np.array(g['cases']);n=len(ids)
        raw=X[ids]
        npmass=raw[:,:,:2].mean((1,2))
        pnmass=raw[:,:,2:].mean((1,2))
        delta=npmass-pnmass
        interval=np.random.default_rng(4565).multinomial(n,np.ones(n)/n,2000)/n@delta
        gaps=contributions(raw)
        r=raw.copy();r[:,:,:,3]=0
        without=contributions(r)
        offset=data['slices']['route-1-12'][0]
        tile=np.memmap(OUT/'tiles.bin',mode='r',offset=offset,dtype='<f4',shape=(15,2,40))
        need(np.max(abs(gaps-(tile[i,0]-tile[i,1])))<2e-6,'share')
        heads=[]
        for h in range(40):
            low,high=np.quantile(interval[:,h],[.025,.975]) if n>=5 else [None,None]
            heads.append(dict(share=gaps[h],ex3=without[h]if h!=3 else None,a=npmass[:,h].mean(),b=pnmass[:,h].mean(),diff=delta[:,h].mean(),lo=low,hi=high,positive=int((delta[:,h]>0).sum())))
        tab[g['key']]=dict(n=n,heads=heads,distA=dist[ids[:,:,:2]].mean(),distB=dist[ids[:,:,2:]].mean())
        print(g['key'],n,'dist',tab[g['key']]['distA'],tab[g['key']]['distB'])
        if i in (0,3):print([(h,[round(100*x,4) if x is not None else None for x in list(heads[h].values())[:7]])for h in (3,17,6)])
    save(dest/'route.json',dict(plan=sha(dest/'design.json'),data=tab))
    save(dest/'index.json',dict(state='completed',files={p.name:sha(p)for p in dest.iterdir()},end=clock()))
    print(sha(dest/'route.json'))
if __name__=='__main__':run()
