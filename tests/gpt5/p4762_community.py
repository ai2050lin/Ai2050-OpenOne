"""Attribution-first discovery. Cluster membership is never computed from validation."""
from p4762_panel import *
import networkx as nx
from collections import Counter
from itertools import combinations
def discover(topid,topscore,magn,D,width,anchor):
    assert topid.shape==(T,16)
    support=Counter(map(int,topid.ravel()))
    counts=Counter(pair for r in topid for pair in combinations(sorted(map(int,r)),2))
    graph=nx.Graph()
    for (a,b),n in sorted(counts.items()):
        fa,fb=support[a],support[b]
        if min(fa,fb)>=5 and n>=3 and n*T>=1.5*fa*fb:
            graph.add_edge(a,b,weight=n/(fa*fb)**.5,n=n)
    clusters=nx.community.louvain_communities(graph,seed=4762,weight='weight')
    def decode(i):return (i//width,i%width)
    def name(i):return 'B%d/U%d'%decode(i)
    cards=[]
    for c in clusters:
        mem=sorted(c,key=lambda a:(-graph.degree(a,weight='weight'),a))[:32]
        freq=np.isin(topid,mem)
        if len(mem)<3:continue
        cards.append(dict(members=[name(i)for i in mem],full=len(c),size=len(mem),support=int((freq.sum(1)>=2).sum()),
            mass=float(np.abs(topscore*freq).sum()),indices=mem,all=[name(i) for i in sorted(c)]))
    cards.sort(key=lambda x:(-x['support'],-x['mass'],x['indices'][0]))
    assert cards,'No graph component meets preregistration'
    group={}
    for i in cards[0]['indices']:
        j,h=decode(i);group.setdefault(str(j),[]).append(h)
    def match(j,ids,exclude):
        ref=magn[int(j)]
        banned=set(ids+exclude);alt=[]
        for i in ids:
            dist=abs(ref-ref[i]);dist[list(banned)]=np.inf
            ix=int(dist.argmin());banned.add(ix);alt.append(ix)
        return alt
    tri=anchor['trio'];m=str(D-6)
    alt={j:match(j,ids,anchor['rank128'] if j==m else [])for j,ids in group.items()}
    edges=[[name(a),name(b),d['n'],d['weight']]for a,b,d in graph.edges(data=True)]
    return dict(group=group,ctrl=alt,triCtrl=match(m,tri,anchor['rank128']+group.get(m,[])),communities=cards,
        support={name(i):n for i,n in support.items()},edges=edges,networkx=nx.__version__)
