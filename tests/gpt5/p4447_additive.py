"""Exact in-pool ceiling for an arbitrary object score plus a shared part score.
One row per object, one frame and one order at a time. No model, labels or files
are loaded. Different runs for gold pairs and observed pairs. A ceiling is not
a fitted predictor and says nothing about generalization or trained weights.
"""
def ceiling(rows, colours=11):
    """Rows are (object_key, skin_index, flesh_index); -1 means unscorable.
    The caller must not pool different frames, orders or aliases as objects.
    """
    if type(colours) is not int or not 2<=colours<=16:
        raise ValueError('small finite colour inventory required')
    data=list(rows)
    if not data or len({r[0] for r in data})!=len(data):
        raise ValueError('one pair per object and condition required')
    weights=[[0]*colours for _ in range(colours)]
    same=0
    missing=[]
    for key,a,b in data:
        if not all(type(x) is int and -1<=x<colours for x in (a,b)):
            raise ValueError('invalid colour ID')
        if -1 in (a,b):
            missing.append(key)
        elif a==b:
            same+=1
        else:
            weights[a][b]+=1
    # Put i last (largest skin minus flesh preference) in each subset.
    dp=[0]*(1<<colours)
    choice=[-1]*len(dp)
    for mask in range(1,len(dp)):
        for i in range(colours):
            if mask&(1<<i):
                prev=mask^(1<<i)
                score=dp[prev]+sum(x for j,x in enumerate(weights[i]) if prev&(1<<j))
                if choice[mask]<0 or score>dp[mask]:
                    dp[mask],choice[mask]=score,i
    mask=len(dp)-1
    high=[]
    while mask:
        i=choice[mask]
        high.append(i)
        mask^=1<<i
    order=high[::-1]
    rank={v:i for i,v in enumerate(order)}
    # A constructive witness, including unconstrained object-specific intercepts.
    part=[2*rank[k] for k in range(colours)]
    witness={}
    lost=[]
    for key,a,b in data:
        if -1 in (a,b):continue
        base=[-2*colours]*colours
        base[b]=0
        if a!=b and rank[a]>rank[b]:base[a]=-1
        if rank[a]<rank[b]:lost.append(key)
        skin=[v+p for v,p in zip(base,part)]
        if (skin.count(max(skin))!=1 or base.count(max(base))!=1 or
              ((skin.index(max(skin)),base.index(max(base)))==(a,b))!=(rank[a]>=rank[b])):
            raise ArithmeticError('nonconstructive order')
        witness[key]=base
    n=len(data)-len(missing)
    if n-len(lost)!=same+dp[-1]:
        raise ArithmeticError('ceiling mismatch')
    return dict(total=len(data),valid=n,missing=missing,same=same,
                maximum=(same+dp[-1] if n else None),minimum_joint_errors=(len(lost) if n else None),
                order_low_to_high=order,one_optimal_loss_set=lost,
                skin_bonus=part,flesh_bonus=[0]*colours,intercepts=witness)
