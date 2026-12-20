"""Predict the external gallery margin from prefix states of a single scientific query.
The common-name gallery is static. No lookup of the correct edge during prediction."""
import p4524_base
from p4529_base import *
def forecast29(q,log):
    r,m=samples29();train=bundle27('train');old=layout16()
    # Unknown scientific input through c. Common gallery is precomputed, independent
    # of the true matched row. No association label or second query reaches fitting.
    A=meta28();n=len(r);N=len(A)
    alias=dict(a=[dict(v,taxon=v['historical'],alias=v['common'])for v in r]);alias['seq']=seqs27(alias['a'])
    cur=dict(a=[dict(v,alias=v['common'])for v in r]);cur['seq']=seqs27(cur['a'])
    catalog=dict(a=A,seq=seqs27(A));co=coeff28()
    X=lex27(train,0);Z=lex27(train,1);C=lex27(catalog,1)
    spell=np.zeros((2,n,N))
    for b,x in enumerate((cur,alias)):
        P=lex27(x,0)
        for k,key in enumerate(LEX27):
            spell[b]+=co[k]*(kernel27(P[key],C[key])-kernel27(P[key],Z[key]).mean(1)[:,None]
                         -kernel27(X[key],C[key]).mean(0)[None,:]+kernel27(X[key],Z[key]).mean())
    steps=[5,12,20,27,30,33];data={}
    def origin(l,p):
        Y=unit23(state27(train,l,p)[:,0]);mu=Y.mean(0)
        w=Y-mu
        return mu,unit23(w)
    queries=m['slots'][:,:2].ravel()
    def readQ(l,p,mu):
        return unit23(unit23(B17(slice26(old,queries,l)[:,p]).astype(float).reshape(n,2,2,-1))-mu)
    # Use only existing common gallery at each site, never target-side future states.
    def gallery(l,p):
        def take(d,k):
            H=np.load(d/('hs%d.npy'%l),mmap_mode='r').reshape(-1,2,2,4,5120)
            return H[k,1,:,p]
        a=take(D27,np.arange(895));h=take(D25,panel28(P26)['test'])
        u=np.array([[old['ids'][v['alias'],o]for o in (2,4)]for v in A[1323:]])
        y=slice26(old,u.ravel(),l)[:,p].reshape(len(u),2,-1)
        return unit23(unit23(B17(np.concatenate((a,h,y))).astype(float))-unit23(state27(train,l,p)[:,1]).mean(0))
    early=np.broadcast_to(spell[:,None,None],(2,2,2,n,N)).copy()
    candidates={k:np.zeros_like(early)for k in ['direct27','direct33','fit27','fit33']}
    R=panel28(F28)['rms']
    for j,(site,l,p)in enumerate(SITES27):
        V=gallery(l,p)
        mu,Y=origin(l,p)
        if l<=12:
            inputs=dict(early=readQ(l,p,mu))
        else:
            # Pooled-scalar ridge trajectory, separately by role and order.
            demo=[];held=[]
            for cut in steps:
                center,T=origin(cut,p)
                demo.append(T);held.append(readQ(cut,p,center))
            inputs={}
            for cutoff,end in [(27,4),(33,6)]:
                name='fit'+str(cutoff)
                inputs['direct'+str(cutoff)]=held[end-1]
                W=[]
                for o in (0,1):
                    D=np.stack([s[:,o].ravel()for s in demo[:end]],axis=1)
                    # Shrinkage times mean Gram diagonal; no fitted intercept.
                    gram=D.T@D;w=np.linalg.solve(gram+.10*gram.diagonal().mean()*np.eye(end),D.T@Y[:,o].ravel())
                    W.append(w)
                data[site+'_'+name]=np.stack(W)
                inputs[name]=np.einsum('ol,lnbod->nbod',data[site+'_'+name],np.stack(held[:end]),optimize=True)
        for name,H in inputs.items():
            out=early if name=='early' else candidates[name]
            for o,s in itertools.product(range(2),repeat=2):
                out[:,o,s]+=co[8+j]*R[j,0,o]*R[j,1,s]*(H[:,:,o].transpose(1,0,2)@V[:,s].T)
        log(site,1+j,8)
    for X in candidates.values():X+=early
    candidates['early']=early;candidates['spelling']=np.broadcast_to(spell[:,None,None],early.shape)
    # Seal predictions (rival choices and top two) before obtaining targets.
    top={};second={}
    for k,x in candidates.items():
        top[k]=x.argmax(-1);second[k]=np.partition(x,-2,axis=-1)[...,-2]
    log('predicted',6,8)
    G=panel28(G29);owner=m['who'];I=np.arange(n)
    truth=G['candidate_gap'][0];real=G['candidate_rival'][0]
    change=truth[1]-truth[0]
    groups=groups29(m);weights={k:weights29(r,v)for k,v in groups.items()}
    meta=np.array([x['color']for x in A]);equal=meta[owner,None]==meta[None,:]
    rows=[];cases=[]
    for k,x in candidates.items():
        val=x[...,I,owner];high=x.max(-1);alt=np.where(top[k]==owner,second[k],high)
        gap=val-alt
        if k=='early':need(abs(gap-G['early_gap'][0]).max()<1.e-9,'early anchor')
        data[k+'_pred']=gap;data[k+'_top']=top[k]
        restricted=x.copy();restricted[...,I,owner]=-np.inf
        rival=restricted.argmax(-1)
        restricted[...,~equal]=-np.inf
        same=val-restricted.max(-1);data[k+'_restricted']=same
        # Only evaluation uses reference-color masks and membership.
        dy=gap[1]-gap[0]
        def avg(z):return z.reshape(-1,n).mean(0)
        for label,pick in groups.items():
            w=weights[label];e=avg(change**2)[pick];res=avg((dy-change)**2)[pick]
            row=dict(method=k,scope=label,n=int(pick.sum()),first=int((gap[...,pick]>1.e-7).all((0,1,2)).sum()))
            rates=dict(rival=avg(rival==real),top=avg(top[k]==np.where(truth>1.e-7,owner,real)),
                sameRival=avg(restricted.argmax(-1)==G['candidate_sameRival'][0]),
                absMarginError=avg(abs(gap-truth)),sameError=avg(abs(same-G['candidate_samegap'][0])))
            for tag,z in rates.items():ci21(row,tag,w@z[pick])
            ci21(row,'changeR',1-(w@res)/(w@e));rows.append(row)
        for j,v in enumerate(r):
            cases.append(dict(method=k,code=v['code'],index=j,alias=v['historical'],realChange=change[:,:,j].mean(),
                 estimate=dy[:,:,j].mean(),mse=((dy[:,:,j]-change[:,:,j])**2).mean(),rivalMatch=int((rival[:,:,:,j]==real[:,:,:,j]).sum())))
        log(k,7,8)
    archive20(P29,**data);log('save',8,8)
    return dict(limit='Predicts fixed external ranking, NOT native color correctness. Precomputed common gallery with final features. Same-color subsets and true edges enter only at evaluation. Forward only. Change R relative to zero change with square loss. Exposed data, no new decision rule.'),cases,rows
if __name__=='__main__':
    stage29(P29,forecast29,'Diagnostic only after looking at ranking residuals. Predict fixed scale external scores of scientific queries from early layers through 27 or 33. Fit pooled scalar trajectory ridge .10 on 155 development, separate site/order, never fit 164. Static late common gallery, original lexical block plus name12 and answer7. Compare last state, early-only, spelling and zero change. Outcome mean square change gain R, top and hardest rival agreement. No use as safety gate.',[M29,G29])
