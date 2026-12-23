"""Compare same-genus assignment with one-query retrieval, using old inputs and new question positions."""
from p4554_base import *
from p4554_suffix import POINTS,WINDOWS,select54,groups54
from p4553_natural import LEVELS
from p4553_signal import tri
def pockets():
    idx,bank=select54()
    ids={v['id']:i for i,v in enumerate(bank)}
    pairs=docs54()['test']
    ab=np.array([[ids[k]for k in p['subj']]for p in pairs])
    changed=np.array([p['changed']for p in pairs])
    strict=changed&np.array([p['plain']and all(not tri(a.split()[-1])&tri(b.split()[-1]) for a,b,c in p['names'])for p in pairs])
    full=np.load(SRC53/'identity/local/identity.npz')['full'][idx]
    same=np.array([p['same']for p in pairs])
    four=full[ab[:,0]]>=4
    eq=np.array([p['matchCue']for p in pairs])
    sets=[]
    for name,m in dict(changed=changed,strict=strict,strictSame=strict&same,strictDiff=strict&~same,four=strict&four,strictEq=strict&eq).items():
        examples=[pairs[i]for i in np.flatnonzero(m)]
        if len(examples)>0:sets.append((dict(group=name,**meta49(examples)),m,group49(examples)))
    return ab,bank,sets
def readouts(gram,bank,ab):
    # Per method and per genus. 6 prompts (current 0,1; history 2,3; common 4,5).
    g=groups54(bank);start=0
    k=len(gram);aff=np.full((k,len(ab),2,2,2),np.nan)
    rank=np.zeros((k,len(bank),2));both=np.zeros_like(rank);full=np.zeros_like(rank)
    for ix in g:
        m=len(ix);n=m*6
        mat=gram[:,start:start+n*n].reshape(k,m,6,m,6)
        start+=n*n
        y=np.flatnonzero(np.isin(ab[:,0],ix))
        l,r=np.searchsorted(ix,ab[y]).T
        for reg in [0,1]:
            # inner products of isolated common vs one scientific form
            sim=mat[:,:,4:6,:,2*reg:2*reg+2].transpose(0,1,3,2,4)
            aff[:,y,reg]=sim[:,l,l]-sim[:,l,r]-sim[:,r,l]+sim[:,r,r]
            # externally center each prompt and name class in genus; normalize by self norm
            def length(s):
                z=mat[:,:,s,:,s]
                h=z-z.mean(3,keepdims=True)-z.mean(1,keepdims=True)+z.mean((1,3),keepdims=True)
                return np.sqrt(np.stack([h[:,a,:,a,:].diagonal(axis1=-2,axis2=-1)for a in range(m)],1).clip(min=1e-20))
            h=sim-sim.mean(2,keepdims=True)-sim.mean(1,keepdims=True)+sim.mean((1,2),keepdims=True)
            z=h/length(slice(4,6))[:,:,None,:,None]/length(slice(2*reg,2*reg+2))[:,None,:,None,:]
            mx=z>=z.max(2,keepdims=True)-1.e-10
            diag=lambda x:np.stack([x[:,a,a]for a in range(m)],1)
            rank[:,ix,reg]=diag(mx/mx.sum(2,keepdims=True)).mean((2,3))
            one=mx&(mx.sum(2,keepdims=True)==1)
            both[:,ix,reg]=diag(one).all((2,3))
            rev=z>=z.max(1,keepdims=True)-1.e-10
            full[:,ix,reg]=diag(one&rev&(rev.sum(1,keepdims=True)==1)).all((2,3))
    require(start==gram.shape[1]and np.isfinite(aff).all(),'index')
    return aff,rank,both,full
def inputGram():
    # Per-genus matrices in P4553 are contiguous in name order, including other families.
    x=np.load(SRC53/'natural/local/field.npz')['gram']
    by=[];start=0;bank=roster53()['bank'];order=[]
    for ix in groups54(bank):
        n=len(ix)*6
        if len(ix)>1 and not bank[ix[0]]['dev']:
            by.append(x[:,0,start:start+n*n]);order.extend(ix)
        start+=n*n
    keep,bank=select54()
    require(order==[keep[i]for group0 in groups54(bank)for i in group0],'index')
    return np.concatenate(by,1)
def run(d,store):
    ab,bank,sets=pockets();z=load54('isolated')
    g0=inputGram();baseN=len(LEVELS)
    g=np.concatenate([g0,z['gram'].reshape(len(POINTS)*6,-1)])
    ids=[('name',l)for l in LEVELS]+[(kind+where,level)for level in POINTS for kind in ('raw','diff') for where in ('Break','Color','End')]
    inputs,top,ok,two=readouts(g,bank,ab)
    require(len(ids)==len(g),'shape')
    ref=np.load(SRC53/'link/local/contrast.npz')['values']
    require(np.allclose(inputs[:baseN].mean((-1,-2)).transpose(1,0,2),ref[:,:,0],atol=1.e-10),'replay')
    x=score49(inputs.mean((-1,-2)))
    match=score49(inputs)
    rows=[];many=[]
    for tag,m,agg in sets:
        for reg in [0,1]:
            for j,(name,l)in enumerate(ids):
                a=x[j,m,reg];c=x[0,m,reg]
                r0=match[j,m,reg]
                vals=dict(pair=a,gain=a-c,both=(x[j,m,:]==1).all(1),allFrames=(r0==1).all((1,2)),average=r0.mean((1,2)))
                rows.append(summary49(dict(**tag,reg=reg,source=name,layer=l),agg,vals))
    masks=np.load(SRC53/'relative/local/matrices.npz')
    keep=z['keep'];sizes=np.load(SRC53/'identity/local/identity.npz')['full'][keep]
    for group0 in ['eval','changed','strict','four']:
        m=masks[group0+'Mask'][keep]
        vs=[bank[i]for i in np.flatnonzero(m)];agg=group49(vs)
        for j,(name,l)in enumerate(ids):
            passed=(two[j,m]==1).all(1)
            solo=(ok[j,m]==1).all(1)
            row=dict(group=group0,source=name,layer=l,**meta49(vs),oneWay=int(solo.sum()),bidirectional=int(passed.sum()))
            many.append(summary49(row,agg,dict(cur=top[j,m,0],old=top[j,m,1],average=top[j,m].mean(1),
                overInput=(top[j,m]-top[0,m]).mean(1),chance=1/sizes[m],overRandom=top[j,m].mean(1)-1/sizes[m])))
    for key,arr in [('pairs',rows),('many',many)]:check41(d,key+'.csv',arr,store)
    pack(d,'patterns.npz',dict(contrast=inputs,rank=top,passed=two,one=ok,source=np.array([a+str(b)for a,b in ids]),pair=ab),store)
    print('panels',[a for a,_,_ in sets])
if __name__=='__main__':
    spec=dict(SPEC,analysis="Same strict panel as P4553/link. Pair tests on (A_common-B_common) dot (A_scientific-B_scientific) with normalized per-question vectors averaged over frames, for each register. For many-way rank allow all congeneric competitors including ones with surface overlap; center per prompt in genus and reunit. Top averaged common to both scientific names and question combinations. Require all frames and both directions for bidirectional common-scientific, not scientific-scientific. No formal confirmation on reused taxa or selected levels. Primary diffColor20 vs name0, replicates 12/28. Other contrasts exploratory.")
    calc(protocol('rank',spec,['rank','suffix','isolated'],['isolated']),run)
