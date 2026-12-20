"""P4453 follow-up on unpooled token logits. No tokenization, fitted features or GPU.
The unknown per-prompt offset is allowed to be arbitrary. Unstored logits are
upper-bounded, never imputed as runner-up equalities.
"""
from fractions import Fraction as F


def require(p,msg):
    if not p: raise ValueError(msg)


def arcs(records, mapping, colour_only, slack=None, matched=False):
    """An edge j->i implies offset[i]-offset[j] >= lower[i,t]-upper[j,t].
    lower[i,t] uses the observed skin score of t and an upper bound for flesh,
    upper[j,t] uses the observed flesh score of t and an upper bound for skin.
    """
    def cap(row,t):
        if t in row['top']:return row['top'][t]
        value=min(row['top'].values())
        if slack is not None and t in mapping:
            value=min(value,row['group'][mapping[t]]+slack)
        return value
    require(slack is None or slack>=0,'negative cap allowance')
    require(len(set(p['item'] for p in records))==len(records)>0,'object IDs')
    result={}
    for i in records:
        for j in records:
            if matched and i['length']!=j['length']:continue
            a,b=i['rows']
            c,d=j['rows']
            for t in sorted(a['top'].keys() & d['top'].keys()):
                if colour_only and t not in mapping:continue
                terms=(a['top'][t],cap(b,t),cap(c,t),d['top'][t])
                weight=terms[0]-terms[1]-terms[2]+terms[3]
                edge=(j['item'],i['item'])
                if edge not in result or weight>result[edge]['weight']:
                    result[edge]=dict(weight=weight,token=t,terms=terms,
                       rows=[r['case_id'] for r in [a,b,c,d]],known=[t in r['top'] for r in [a,b,c,d]])
    return result


def bound(vertices, edges):
    """Exact largest mean positive cycle via max-plus walks up to n.
    Also give a feasible potential after subtracting the mean from every edge.
    """
    vertices=list(vertices)
    require(len(set(vertices))==len(vertices)>0,'vertices')
    require(all(a in vertices and b in vertices for a,b in edges),'foreign endpoint')
    best=F(0)
    witness=[]
    for start in vertices:
        current={start:(F(0),[])}
        for length in range(1,len(vertices)+1):
            nxt={}
            for edge,e in edges.items():
                a,b=edge
                if a not in current:continue
                total,path=current[a]
                v=total+e['weight']
                if b not in nxt or v>nxt[b][0]:
                    nxt[b]=(v,path+[edge])
            if start in nxt:
                mean=F(nxt[start][0])/length
                if mean>best:
                    best,witness=mean,nxt[start][1]
            if not nxt:break
            current=nxt
    potentials={i:F(0) for i in vertices}
    for _ in range(len(vertices)-1):
        for (a,b),e in edges.items():
            potentials[b]=max(potentials[b],potentials[a]+e['weight']-best)
    require(all(potentials[b]-potentials[a]>=e['weight']-best for (a,b),e in edges.items()),'potential')
    if witness:
        require(sum(edges[e]['weight'] for e in witness)==best*len(witness) and
                all(u[1]==v[0] for u,v in zip(witness,witness[1:]+witness[:1])),'cycle')
    return best,witness,potentials


def report(records,mapping,colour_only,slack=None,matched=False):
    e=arcs(records,mapping,colour_only,slack,matched)
    mean,path,phi=bound([x['item'] for x in records],e)
    def show(edge):
        a,b=edge
        row=e[edge]
        return dict(source=a,dest=b,token=row['token'],weight=str(row['weight']),
            terms=list(map(str,row['terms'])),rows=row['rows'],known=row['known'])
    return dict(arcs=len(e),score_error_lower_bound=str(mean/4),excluded=bool(mean),
                cycle=[show(z) for z in path],potential={str(k):str(v) for k,v in phi.items()},
                inequalities=[show(z) for z in sorted(e)])
