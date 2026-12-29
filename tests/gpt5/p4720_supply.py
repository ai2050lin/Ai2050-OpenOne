"""Post hoc availability audit. Maximum matching validates scarcity independently of greedy ordering."""
from p4720_extend_score import *
import networkx as nx
def runall():
    more=read(ex/'roster.json');es=edges+more['edges'];ps=plants+more['plants']
    pos={r['obj']:i for i,r in enumerate(ps)}
    assert len(ps)==len(pos)
    data=list(csv.DictReader((ex/'all_pairs.csv').open(encoding='utf-8-sig')))
    assert len(data)==len(es)
    yy=np.array([r['gold'][0]for r in ps]);lp,rp=np.array([[pos[x]for x in z['ab']]for z in es]).T
    wts=np.zeros((len(ps),11));wts[np.arange(len(ps)),yy]=1.
    wts-=wts.mean(1,keepdims=True)
    output={}
    for tag in MODELS:
        a=np.load(R/'basis'/tag[0]/'test.npz');b=np.load(R/'validate'/tag[0]/'test.npz');c=np.load(ex/'test'/tag[0]/'test.npz')
        one=comparison(dict(behavior=a['behavior'],plant=b['plant'],common=b['common']),meta,80)
        two=comparison(c,more,0)
        t=np.concatenate([one['w'],two['w']],axis=3)
        # Residual after dropping the known catalogue color vs the other ten
        t=t-(t*wts).sum(-1,keepdims=True)*wts/(10/11)
        h=t[:,:,0];l=t[:,:,1]
        tt=.5*(cos(h[:,:,lp],l[:,:,lp])+cos(h[:,:,rp],l[:,:,rp]))
        ww=.5*(cos(h[:,:,lp],l[:,:,rp])+cos(h[:,:,rp],l[:,:,lp]))
        z=np.stack([tt,ww,tt-ww,cos(h[:,:,lp]-h[:,:,rp],l[:,:,lp]-l[:,:,rp])],-1).mean(1)
        flag=np.array([s[tag]=='1'for s in data])
        assert np.array_equal(flag,np.r_[one['ok'],two['ok']])
        m=np.arange(len(es))<len(edges)
        cols=np.concatenate([one['choices'],two['choices']],axis=-1)
        report=dict(dropGold={k:collapsed(es,z,v)for k,v in [('main',m),('extra',~m),('eligible',flag)]},
                 constantHits=int(max(collections.Counter(yy).values())),correctCounts=(cols==yy).sum(2).tolist(),
                 stableSpecies=int((cols==yy).all((0,1)).sum()))
        output[tag]=report
    rows=[]
    for k in [(),*list(itertools.chain.from_iterable(itertools.combinations(MODELS,n)for n in range(1,4)))]:
        key='+'.join(k)or 'all';flag=np.array([all(r[tag]=='1'for tag in k)for r in data])
        for subset,criteria in [('any',np.ones(len(es),bool)),('equal',[r['gap'][1]==0 for r in es]),('clean',[r['clean']for r in es])]:
            graph=nx.Graph()
            for i in np.flatnonzero(flag&criteria):
                e=es[i]
                graph.add_edge(*e['ab'],index=int(i),weight=int(e['clean'])*1000-sum(e['gap']))
            match=nx.max_weight_matching(graph,maxcardinality=True)
            chosen=sorted(graph[a][b]['index'] for a,b in match)
            assert len(set(sum([es[i]['ab']for i in chosen],[])))==len(chosen)*2
            rows.append(dict(model=key,subset=subset,maxPairs=len(chosen),genera=len(set(es[i]['genus']for i in chosen)),rows=chosen))
    write(R/'supply.json',dict(version=nx.__version__,diagnostics=output,available=rows))
    print([(r['model'],r['maxPairs'],r['genera'])for r in rows if r['subset']=='any'])
if __name__=='__main__':runall()
