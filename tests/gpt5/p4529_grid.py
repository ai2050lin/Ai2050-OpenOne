"""Controlled cross of register, order on each side and direction. Preserve fixed-rival scores."""
import p4524_base
from p4529_base import *
METHOD29=['reference','candidate','lexical','early','hidden','chars']
def matrix29(q,log):
    r,a=samples29();m,t,_,get=bank27(q);v,_,_,_,_,_,_=data21()
    owner=a['who'];n=len(owner);I=np.arange(n);J=np.arange(1776)
    alias=dict(a=[dict(x,taxon=x['historical'],alias=x['common'])for x in r]);alias['seq']=seqs27(alias['a'])
    A=lex27(m,0);B=lex27(m,1);X=lex27(alias,0);C=lex27(t,0);D=lex27(t,1)
    par=panel28(M27)['coeff'];co=par[[METHODS27.index(x)for x in ('combined','lexical','chars')]]
    # Per name: scientific current vs all common, scientific historical vs all common,
    # and common vs all *current* scientific competitors (reciprocal).
    raw=np.zeros((2,3,6,2,2,n,len(J)));extra=np.zeros((2,3,n,len(J)))
    for i,tag in enumerate(LEX27):
        P=kernel27(B[tag],C[tag]).mean(1);Q=kernel27(C[tag],D[tag]).mean()
        for j,inp in enumerate((A,X)):
            S=kernel27(inp[tag],B[tag])-P[None,:]-kernel27(inp[tag],D[tag]).mean(1)[:,None]+Q
            for row,V in ([(0,S[owner]),(2,S[:,owner].T)]if not j else [(1,S)]):
                raw[:,row,0]+=co[0,i]*V
                extra[:,row]+=co[1:,i,None,None]*V
    log('spelling',1,12)
    R=panel28(F28)['rms']
    for k,(label,l,p)in enumerate(SITES27):
        mu=unit23(state27(t,l,p)).mean(0);bank=unit23(get(l,p))-mu
        new=unit23(B17(slice26(v,a['slots'][:,1].ravel(),l)[:,p]).reshape(n,2,-1).astype(float))-mu[0]
        for scale in (0,1):
            H=unit23(bank)*R[k,:,:,None] if scale else bank
            Y=unit23(new)*R[k,0,:,None] if scale else new
            for o,s in itertools.product(range(2),repeat=2):
                for i,(left,right) in enumerate([(H[owner,0,o],H[:,1,s]),(Y[:,o],H[:,1,s]),(H[owner,1,s],H[:,0,o])]):
                    raw[scale,i,k+1,o,s]=co[0,k+8]*(left@right.T)
        log(label,k+2,12)
    guards=panel28(Y28);truth=np.array([x['color']for x in m['a']])
    g=truth[owner,None]==truth[None,:];g[I,owner]=False
    need(g.any(1).all(),'same hue competition')
    data={};summary=[];cases=[]
    # axes: side, current/historical, scientific order, common order, subject
    dims=(2,2,2,2,n)
    for h,method in enumerate(METHOD29):
        if h<2:parts=raw[h];V=parts.sum(1)
        elif h==3:V=raw[1][:,[0,1,3]].sum(1)
        elif h==4:V=raw[1,:,1:].sum(1)
        else:V=np.broadcast_to(extra[int(h==5),:,None,None],(3,2,2,n,len(J)))
        rank=np.zeros(dims,int);rival=rank.copy();same=rank.copy();rm=rank.copy()
        gap=np.zeros(dims);target=gap.copy();samegap=gap.copy()
        for d,b,o,s in itertools.product(range(2),repeat=4):
            c=d,b,o,s
            v0=V[b,o,s,I,owner]
            z=V[2 if d else b,o,s].copy();z[I,owner]=-np.inf
            target[c]=v0
            rank[c]=1+(z>=v0[:,None]-1e-7).sum(1)
            rival[c]=np.argmax(z,1);gap[c]=v0-z[I,rival[c]]
            z[~g]=-np.inf
            same[c]=1+(z>=v0[:,None]-1e-7).sum(1)
            rm[c]=np.argmax(z,1);samegap[c]=v0-z[I,rm[c]]
        if h<2:
            for b,o,d in itertools.product(range(2),repeat=3):
                need(np.array_equal(rank[d,b,o,1-o,:164],guards[method][b,0,o,:,d]),'replay '+method)
            # Re-evaluate every condition against the winning opponent from every other
            # condition of the same direction, including its own. No threshold-based pruning.
            blocks=np.zeros((2,8,8,n,6))
            for d in (0,1):
                for k,(b,o,s)in enumerate(itertools.product(range(2),repeat=3)):
                    for l,j in enumerate(rival[d].reshape(8,n)):
                        blocks[d,k,l]=parts[b,:,o,s,I,owner]-parts[2 if d else b,:,o,s,I,j]
                need(abs(blocks[d,np.arange(8),np.arange(8)].sum(-1)-gap[d].reshape(8,n)).max()<1e-10,'decomposition')
            data[method+'_blocks']=blocks
        for key,arr in dict(rank=rank,gap=gap,same=same,rival=rival,samegap=samegap,sameRival=rm,target=target).items():
            data[method+'_'+key]=arr
        for pop,mask in groups29(a).items():
            for layout in ['opposite','same','all']:
                keep=np.ones((2,2),bool) if layout=='all' else (np.eye(2,dtype=bool)==(layout=='same'))
                worst=rank[:,:,keep].max((0,2))[:,mask]
                pass0,pass1=worst==1
                both=pass0&pass1
                summary.append(dict(method=method,scope=pop,layout=layout,n=int(mask.sum()),old=int(pass0.sum()),new=int(pass1.sum()),both=int(both.sum()),
                    joint=int((both&a['six'][mask]).sum()),oldMedian=float(np.median(worst[0])),newMedian=float(np.median(worst[1]))))
        if h<2:
            for j,item in enumerate(r):
                for d,b,o,s in itertools.product(range(2),repeat=4):
                    ix=d,b,o,s,j;op=m['a'][rival[ix]]
                    cases.append(dict(method=method,code=item['code'],historical=item['historical'],condition=j,
                        query=['scientific','common'][d],version=b,orderSci=o,orderCommon=s,
                        rank=rank[ix],gap=gap[ix],target=target[ix],opponent=op['code'],name=label28(op,1-d),
                        sameColor=op['color']==item['color'],sameGenus=(op['family'],op['genus'])==(item['family'],item['genus']),
                        closestSame=m['a'][rm[ix]]['code'],sameRank=same[ix],sameGap=samegap[ix]))
        log(method,7+h,12)
    archive20(G29,**data)
    return dict(n=n,methods=METHOD29,ordering='d,b,o,s,k: forward/reverse, scientific current/historical, scientific order, common order, record. Order 0 NP 1 PN. blocks[d,b*4+o*2+s,state of rival,k,term].',
        limit='No new centering or weights, same-order cells added only as a matched comparison. Correct choices and same-color subsets for scoring, not supplied to query. Repeated aliases in supplements, never a new lockbox.'),cases,summary
if __name__=='__main__':
    stage29(G29,matrix29,SPEC29['contrast']+' Early score uses candidate spelling and only name12 and answer7 contributions without training. Same-color competition restricted only for evaluation.',[M29])
