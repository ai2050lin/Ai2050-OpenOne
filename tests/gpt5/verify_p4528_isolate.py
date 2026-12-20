"""P4528 controlled alias check after main audit. Stop competition effects from
being assigned to the target. All rankings external. This is not a deployable selector."""
import p4524_base
from p4528_base import *
from p4528_third import U28
Y28=R28/'isolate'
HEAD='71615e6032a2a6697b65abaa38907bd4b3d6ede982ad1cb9eeafc39b4692b269'
def isolate28(q,log):
    need(file_sha(R28/'audit.json')==HEAD,'audit identity')
    audit=read(R28/'audit.json')
    need(all(check28(R28/k)==v for k,v in audit['stages'].items())and
         all(file_sha(HERE/k)==v for k,v in audit['code'].items()),'core lineage')
    m,t,ok,get=bank27(q);a,_,ix,_,_,_,te=data21()
    hist=readcsv16(MIX24);U=panel28(U28);who=U['who']
    rows=m['a'];n=len(rows);v=len(who);assert v==164
    for j,b in zip(who,hist):need(rows[j]['taxon']==b['taxon'],'mapping')
    names=[dict(rows[j],taxon=b['alias'])for j,b in zip(who,hist)]
    alt=dict(a=names,seq=seqs27(names))
    slots=np.array([a['ids'][b['alias'],s] for b in hist for s in (2,4)])
    truth=np.array([inv.HUES.index(rows[j]['color'])for j in who])
    six=ok[who]&(U['after']==truth[:,None]).all(1)
    need(int(six.sum())==19,'answers')
    # Reconstruct each new row. Original and new rows use the identical development origin.
    beta=coeff28();f=panel28(F28);C=f['centered'];N=f['norms'];R=f['rms']
    H=lex27(alt,0);B=lex27(m,1);X=lex27(t,0);Z=lex27(t,1)
    h=np.zeros((6,2,v,n));K=np.arange(v)
    for j,key in enumerate(LEX27):
        h[0]+=beta[j]*(kernel27(H[key],B[key])-kernel27(H[key],Z[key]).mean(1)[:,None]
              -kernel27(X[key],B[key]).mean(0)[None,:]+kernel27(X[key],Z[key]).mean())
    log('historical spelling',1,9)
    scale=np.ones_like(h);newnorm=np.empty((5,v,2))
    for k,(label,l,p)in enumerate(SITES27):
        mu=unit23(state27(t,l,p)).mean(0)
        old=unit23(get(l,p)[:,1])-mu[1]
        new=unit23(B17(slice26(a,slots,l)[:,p]).astype(float).reshape(v,2,-1))-mu[0]
        newnorm[k]=np.linalg.norm(new,axis=2)
        for o in (0,1):
            h[k+1,o]=beta[8+k]*(new[:,o]@old[:,1-o].T)
            scale[k+1,o]=R[k,0,o]*R[k,1,1-o]/newnorm[k,:,o,None]/N[k,None,:,1,1-o]
        log(label,2+k,9)
    earlier=panel28(N28);cases=[];summary=[];data=dict(who=who,six=six)
    fam=[rows[j]['family'] for j in who]
    stats={}
    for index,method in enumerate(['reference','candidate']):
        S=C[0].copy();Y=h.sum(0) if not index else (h*scale).sum(0)
        for k in range(5):
            for o in (0,1):
                part=C[k+1,o]
                if index:
                    part=part*(R[k,0,o]/N[k,:,0,o,None])*(R[k,1,1-o]/N[k,None,:,1,1-o])
                S[o]+=part
        # For historical targets only, common-name queries keep the original
        # 1775 other scientific candidates. Conversely, change the other 163 only.
        rc=np.zeros((2,2,2,v,2),int)
        for o in (0,1):
            for target,A in enumerate([S[o,who,:],Y[o]]):
                val=A[K,who]
                other=A.copy();other[K,who]=-np.inf
                direct=1+(other>=val[:,None]-1.e-7).sum(1)
                for changed in (0,1):
                    rivals=S[o,:,who].copy()
                    if changed:rivals[:,who]=Y[o][:,who].T
                    rivals[K,who]=-np.inf
                    reverse=1+(rivals>=val[:,None]-1.e-7).sum(1)
                    rc[target,changed,o]=np.stack([direct,reverse],1)
                    # Scalar insertion check in each reciprocal lookup.
                    for w,j in enumerate(who):
                        col=S[o,:,j].copy()
                        if changed:col[who]=Y[o,:,j]
                        col[j]=val[w]
                        order=np.sort(col)
                        need(n-np.searchsorted(order,val[w]-1.e-7)==reverse[w],'insertion')
        need(np.array_equal(rc[0,0],earlier['full_'+method][:,who]),'original')
        need(np.array_equal(rc[1,1],U[method][:,who]),'simultaneous')
        need(np.array_equal(rc[:,0,:,:,0],rc[:,1,:,:,0]),'direction')
        data[method]=rc
        W=rc.max((2,4));good=W==1;ref=good[0,0];info={}
        for i,j,tag in [(0,0,'original'),(1,0,'target'),(0,1,'others'),(1,1,'both')]:
            wins=good[i,j]
            for pop,mask in [('all',np.ones(v,bool)),('sixAnswers',six)]:
                z=W[i,j,mask];w=ref[mask];y=wins[mask]
                draw=draw14([b for b,b0 in zip(fam,mask)if b0])
                line=dict(method=method,condition=tag,scope=pop,n=int(mask.sum()),
                   hits=int(y.sum()),retain=int((w&y).sum()),loss=int((w&~y).sum()),added=int((~w&y).sum()),
                   median=float(np.median(z)),bothTopTen=int(((z<=10)&(W[0,0,mask]<=10)).sum()),
                   direct=int((rc[i,j,:,:,0].max(0)[mask]==1).sum()),reverse=int((rc[i,j,:,:,1].max(0)[mask]==1).sum()))
                ci21(line,'gain',draw@(y.astype(float)-w)/draw.sum(1))
                summary.append(line)
                if pop=='all':info[tag]=[line['hits'],line['retain'],line['loss'],line['added']]
        stats[method]=info
        for j,u in enumerate(who):
            v0=rows[u];cases.append(dict(method=method,code=v0['code'],family=v0['family'],taxon=v0['taxon'],historical=names[j]['taxon'],
              common=v0['alias'],sixRight=bool(six[j]),original=W[0,0,j],onlyTarget=W[1,0,j],onlyOthers=W[0,1,j],both=W[1,1,j],
              directOld=rc[0,0,:,j,0].max(),directNew=rc[1,0,:,j,0].max(),reverseOld=rc[0,0,:,j,1].max(),reverseNew=rc[1,0,:,j,1].max()))
        log(method,7+index,9)
    archive20(Y28,**data);log('done',9,9)
    return dict(core=HEAD,stats=stats,order=['wins','retained','removed','added'],
        limit='Post hoc, 164 species with recorded historical labels, 1776 candidates per query. Selection masks for evaluation only. Top ten diagnostic seen before planning. Neither an editing mechanism nor an independent test.'),cases,summary
if __name__=='__main__':
    stage28(Y28,isolate28,'Supplement to main audit '+HEAD+'. Post hoc. Factor target-only scientific substitution versus changing only the other 163 and versus simultaneous changes. Keep common names, roster size and scoring formulas fixed. Verify both endpoints against saved ranks and reciprocal insertion by sorting. Separate four-view unique wins from descriptive worst rank and top-ten overlap. Full 164 and the exposed 19 six-answer cases. No gate changes.',[F28,N28,U28],['p4528_third.py','p4528_audit.py'])
