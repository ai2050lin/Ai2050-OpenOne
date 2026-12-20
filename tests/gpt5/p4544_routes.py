"""Position-specific factorial interventions, early key/value separation and delayed release."""
from p4544_driver import *
SUB=['A','B','C','AB','AC','BC']
ARMS44=['F','W','P','restore']+['start'+s for s in SUB]+['read'+s for s in SUB]+['current','priorK','priorV']+['clear'+str(j) for j in [2,4,6,8,10]]
SPEC=dict(SCOPE44,arms=ARMS44,cuda=True,seconds=3000,
 question='Do shared-ID name positions C contribute via a one-time B0 write or are they regenerated? Can earlier name V or K alone transfer their effect through B0?',
 intervention='Factorial A,B,C at hs1 once (start) or controlled input to terminal query hs4..11 at every layer (read), taking natural donor W for the named groups, recipient F for the others. First difference A cannot see subsequent B,C. Read is a path clamp, not a prediction. In clearN C is held F from hs1 through hsN inclusive, released after. startAB clears only hs1. W prior name K and V, current uses own donor Q,K,V plus recipient earlier K,V, priorK or priorV switch only earlier K or V. Contrast W-current paired by position and through final output. Same old F,W,P,restore checkpoints for calibration. No change to logits or labels as inputs.',
 criteria='Primary same-token test on C-present different-color aliases. R=1-SSE to W/energy W-F. Call regeneration only if C state recovery for startAB at hs4 lower>.5 and startAB R exceeds readAB R at final (paired lower>0) on both orders, both scoring precisions. Diagnose readC vs readAB and activation interactions without unique credit. Analyze A/B/C factorial sums, late error, same-color damage. Prefer prior V (or K) only if conditional recovery of W-current lower>.5 and complement upper<.5 on B,C hs1 and endpoints in both orders. C-free and earlier causally invisible tokens must be unchanged exactly. Bounds unadjusted, same data.',
 files='hs12/h40 only arms[4:], controls identical to P4542 chain [0,1,4,5]. traces same layout as P4543, timeline replaces diff/same by A/B. units local: per-token maps for W-current prior K, V, both, no prior; statistics normalized per head in log mass and probability, and actual MLP energies.')
def choose(t,sel):
    a,b,c=sel
    return t.stack([a,b,c,a|b,a|c,b|c],1)[...,None]
def clamp(t,x,l,sel):
    f=x[:,:1,:-1];d=x[:,1:2,:-1]
    if l>=4:x[:,10:16,:-1]=t.where(choose(t,sel),d,f)
    for i,n in enumerate([2,4,6,8,10]):
        if l<=n:x[:,19+i,:-1]=t.where(sel[2][...,None],f[:,0],x[:,19+i,:-1])
def start(t,net,layer,x,mask,rot,kk,ii,fit,abc,span):
    loc=ii[:,None];peer=ii^1;sub=kk[:,:-1];w=sub.shape[1];sa=layer.self_attn
    sel=[a.gather(1,sub)for a in abc]
    q,k,v,h,b,op,fn=parts(t,net,layer,x,mask,rot)
    F=x+op(h);_,_,z,m=fn(F);F=F+m
    require(t.equal(F,layer(x,attention_mask=mask,position_embeddings=rot,use_cache=False)),'natural')
    y=x+op(b);*_,mp=fn(y)
    def donor(a):return a[peer[:,None],sub]
    f=F[loc,sub];d=donor(F)
    require(t.equal(f[~(sel[0]|sel[1]|sel[2])],d[~(sel[0]|sel[1]|sel[2])]),'no future')
    rows=t.stack([f,d,donor(y+mp),donor(y+m)],1)
    once=t.where(choose(t,sel),d[:,None],f[:,None])
    # In donor row r, k[peer] and v[peer] contain the unchanged recipient prompt.
    # SDPA with isolated replacement of only position i, keep exactly its query.
    def hybrid(attach_k,attach_v):
        key=k if attach_k else k[peer];val=v if attach_v else v[peer]
        cur=t.zeros_like(h)
        for pos in sub.unbind(1):
            ka=key.clone();va=val.clone()
            ka[ii,:,pos]=k[ii,:,pos];va[ii,:,pos]=v[ii,:,pos]
            out=t.nn.functional.scaled_dot_product_attention(q,ka,va,attn_mask=mask,scale=sa.scaling)
            cur[ii,:,pos]=out[ii,:,pos]
        r=x+op(cur);_,_,zz,add=fn(r)
        return donor(r+add),donor(zz)
    hybrid0,hybridK,hybridV=[hybrid(*flags)for flags in [(0,0),(1,0),(0,1)]]
    pack=t.stack([a[0]for a in [hybrid0,hybridK,hybridV]],1)
    for i in range(3):
        at=~(sel[1]|sel[2])
        require(t.equal(pack[:,i][at],d[at]),'first query')
    require(t.equal(pack[:,0][sel[2]],f[sel[2]]),'matched C')
    data=t.cat([rows,once,d[:,None].expand(-1,6,-1,-1),pack,d[:,None].expand(-1,5,-1,-1)],1)
    last=F[ii,kk[:,-1]][:,None,None].expand(-1,len(ARMS44),-1,-1)
    # For a fixed current Q,K and a fixed prompt, changing earlier keys changes previous-name mass and denominator.
    diag=t.eye(64,device=x.device,dtype=t.bool)[None,None]
    other=span[:,None,None,:]&~diag
    def mass(keys):
        s=(q.float()@keys.float().transpose(-1,-2))*sa.scaling
        s=s.masked_fill(~mask,-t.inf)
        p=t.softmax(s,-1)
        return t.stack([s.logsumexp(-1),(p*other).sum(-1),p.diagonal(dim1=-2,dim2=-1)],-1)
    orig=mass(k)
    # Replace diagonal in the recipient-key score matrix with the donor self score.
    s=t.where(diag,q.float()@k.float().transpose(-1,-2),q.float()@k[peer].float().transpose(-1,-2))*sa.scaling
    s=s.masked_fill(~mask,-t.inf);p=t.softmax(s,-1)
    mix=t.stack([s.logsumexp(-1),(p*other).sum(-1),p.diagonal(dim1=-2,dim2=-1)],-1)
    def score(y,base,target):
        x=y.float()-base.float();ref=target.float()-base.float()
        return t.stack([sq(ref-x),sq(x),dot(x,ref)],-1)
    def compare(i,tr):
        base=hybrid0[i]
        return t.stack([score(vv,base,tr)for vv in [base,hybridK[i],hybridV[i],tr]],2)
    aux=dict(mass=donor(t.stack([mix,orig],-2).transpose(1,2)),hidden=compare(0,d),mlp=compare(1,donor(z)))
    return t.cat([data,last],2),aux
if __name__=='__main__':
    p=protocol('routes',SPEC,['driver','routes'],['reuse'])
    layout=layout42()
    p.update(rows=layout[1].tolist(),nominal=check_phase(.05,len(set(layout[0]['meta']['subject'][layout[2]])),.10))
    require(p['nominal']['pass'] and len(ARMS44)==24,'nominal')
    execute(p,layout,start,clamp)
