"""Order certificates and leave-genus-out colour shifts, for one fixed prompt condition."""
from functools import lru_cache
from itertools import combinations
from fractions import Fraction as F
import numpy as np
from p4447_additive import ceiling


def require(value, message):
    if not value:
        raise ValueError(message)


def winner(v):
    ids = np.flatnonzero(v == max(v))
    return int(ids[0]) if len(ids) == 1 else -1


def cycle(edges):
    """A directed cycle is a sufficient refutation of a strict ordering."""
    graph = {}
    for a,b in edges:
        graph.setdefault(a, []).append(b)
    done, stack = set(), []
    def visit(a):
        if a in stack:
            return stack[stack.index(a):]+[a]
        if a in done:
            return []
        stack.append(a)
        for b in graph.get(a, []):
            result = visit(b)
            if result:
                return result
        stack.pop()
        done.add(a)
        return []
    for a in graph:
        found = visit(a)
        if found:
            return list(zip(found,found[1:]))
    return []


def order_bound(rows, is_token=False):
    """Exact minimum via deleting one whole arc of any cycle. Small (<=20) edge set.
    Independent from the P4447 vertex-subset DP. Parallel arcs count separately.
    """
    require(len(set(i for i,_,_ in rows)) == len(rows) and len(rows)>0, 'duplicate/empty panel')
    support, missing, same = {}, [], []
    for i,a,b in rows:
        require(min(a,b)>=-1 and (is_token or max(a,b)<11), 'label')
        if -1 in (a,b):
            missing.append(i)
        elif a==b:
            same.append(i)
        else:
            support.setdefault((a,b),[]).append(i)
    @lru_cache(None)
    def solve(edges):
        loop=cycle(edges)
        if not loop:
            return 0,()
        options=[]
        for edge in loop:
            v,cut=solve(tuple(e for e in edges if e!=edge))
            options.append((v+len(support[edge]),(edge,*cut)))
        return min(options)
    edges=tuple(sorted(support))
    cost,cut=solve(edges)
    n=len(rows)-len(missing)
    answer=dict(valid=n,missing=missing,same=same,minimum_errors=cost if n else None,
                maximum=n-cost if n else None, feasible=(cost==0) if n else None,
                cycle=[dict(skin=a,flesh=b,items=support[a,b]) for a,b in cycle(edges)],
                an_optimal_drop=[i for e in cut for i in support[e]])
    if not is_token:
        dp=ceiling(rows)
        require((dp['valid'],dp['minimum_joint_errors'],dp['maximum'])==
                (n,answer['minimum_errors'],answer['maximum']),'different ordering optima')
        answer['witness']=dp
    return answer


def center(x):
    return x-x.mean(axis=-1,keepdims=True)


def shifts(block, genera, generic):
    """One known part of the test noun is supplied. No cross-condition pooling."""
    require(block.shape[0]==len(genera) and block.shape[1]==2 and generic.shape==block.shape[1:],
            'cue dimensions')
    diff=block[:,0]-block[:,1]
    train=np.asarray([[a!=b for b in genera] for a in genera])
    require(train.any(axis=1).all(),'no independent genera')
    average=train.astype(float)@diff/train.sum(axis=1)[:,None]
    return dict(copy=np.zeros_like(diff),generic=np.broadcast_to(generic[0]-generic[1],diff.shape),
                other_genera=average)


def prediction(block,genera,generic):
    """Predict each part's grouped winner from its opposite part and compare with the model."""
    diff=block[:,0]-block[:,1]
    valid=[[winner(row) for row in pair] for pair in block]
    out={}
    for method,adj in shifts(block,genera,generic).items():
        predicted=[[winner(skin-adj[i]),winner(flesh+adj[i])] for i,(skin,flesh) in enumerate(block)]
        target=[v[::-1] for v in valid]
        ok=[[int(a==b and b>=0) for a,b in zip(p,t)] for p,t in zip(predicted,target)]
        out[method]=dict(predicted_flesh_skin=predicted,valid=sum(x>=0 for v in valid for x in v),
            hits=sum(map(sum,ok)),both=sum(all(x) for x in ok),
            hits_by_direction=np.sum(ok,axis=0).tolist(),
            rmse=float(np.sqrt(np.mean((diff-adj)**2))))
    return out


def contrast(pairs, colours):
    """All contrasts are relative to one of the other colours. Prompt offsets cancel.
    Group scores are stored float32. Use exact arithmetic for the saved extremum.
    """
    x=np.array([p['scores'] for p in pairs],dtype=np.float64)
    d=x[:,0]-x[:,1]
    spans=np.array([p['length'] for p in pairs])
    def extrema(matched):
        best=None
        for i,j in combinations(range(len(pairs)),2):
            if matched and spans[i]!=spans[j]:
                continue
            residual=d[i]-d[j]
            a,b=int(np.argmax(residual)),int(np.argmin(residual))
            gap=float(residual[a]-residual[b])
            if best is None or gap>best[0]:
                best=(gap,i,j,a,b)
        if best is None:
            return None
        _,i,j,a,b=best
        def exact(k):
            return sum((-1)**role*(F(float(x[k,role,a]))-F(float(x[k,role,b]))) for role in (0,1))
        u,v=exact(i),exact(j)
        return dict(items=[pairs[i]['item'],pairs[j]['item']],colours=[colours[a],colours[b]],
                    lengths=[int(spans[i]),int(spans[j])],differences=[float(u),float(v)],
                    interaction=str(u-v),min_max_error_bound=str((u-v)/8))
    return dict(all=extrema(False),matched_length=extrema(True))


def evaluate(pairs, generic, colours):
    order={}
    for key in ('gold','emitted','group','token','all_tokens'):
        order[key]=order_bound([(x['item'],*x[key]) for x in pairs],key in ('token','all_tokens'))
    correct=[p['item'] for p in pairs if p['gold']==p['emitted']]
    all_different=[p['item'] for p in pairs if p['group']!=p['emitted']]
    scores=center(np.array([p['scores'] for p in pairs],dtype=np.float64))
    return dict(items=[p['item'] for p in pairs],gens=[p['genus'] for p in pairs],
                both_correct=correct,emitted_vs_group_differ=all_different,order=order,
                contrast=contrast(pairs,colours),
                transfer=prediction(scores,[p['genus'] for p in pairs],center(generic)))


def field_metric(block,genera,generic,lengths):
    """Hold out the full genus. No appearance of other prompts in fitting the shift."""
    delta=block[:,0]-block[:,1]
    total=float((delta**2).sum())
    sse={k:float(((delta-pred)**2).sum()) for k,pred in shifts(block,genera,generic).items()}
    centered=np.zeros_like(delta)
    for length in set(lengths):
        ids=np.flatnonzero(np.array(lengths)==length)
        centered[ids]=delta[ids]-delta[ids].mean(axis=0)
    within=float((centered**2).sum())
    return dict(shift_rms=float(np.sqrt(total/delta.size)),sse=sse,
                heldout_relative_rmse={k:(v/total)**0.5 if total else None for k,v in sse.items()},
                within_length_fraction=within/total if total else None)
