"""Transfer the frozen scores and warning to a different known roster. No refitting."""
import p4524_base
from p4526_trace import *
from p4526_forecast import TAGS26
U26=R26/'repanel'

def slice26(m,ix,l=None):
    path='scores.npy'if l is None else f'hs{l}.npy'
    # m.idx maps each logical input to the physical file containing its original observation.
    a,b=m['idx'][ix].T
    out=None
    for k,d in enumerate([DG,OD,RD,D16]):
        use=a==k
        if not use.any():continue
        files15(d,[path]);v=np.load(d/path,mmap_mode='r')
        if out is None:out=np.empty((len(a),*v.shape[1:]),dtype=v.dtype)
        out[use]=v[b[use]]
    need(np.isin(a,[0,1,2,3]).all(),'files')
    return out
def repanel26(q,log):
    m,u,z,y,f,sub=data26(q)
    old,_,ix,_,_,tr,te=data21()
    names=[old['a'][k]for k in te]
    need(len(te)==453 and not set(f[sub['development']])&{v['family']for v in names},'separate family')
    need(not {v['code']for v in m['a']}&{v['code']for v in names},'separate subjects')
    pos={v['taxon']:k for k,v in enumerate(names)}
    extra=readcsv16(MIX24)
    js=np.array([pos[v['taxon']]for v in extra])
    source=ix[te][:,:,[2,4]]
    third=np.array([[old['ids'][v['alias'],t]for t in (2,4)]for v in extra])
    slots=np.r_[source.ravel(),third.ravel()]
    n0=source.size
    need(len(js)==164 and len(set(js))==164 and len(np.unique(slots))==len(slots),'roster size')
    scores=slice26(old,slots)
    need(np.array_equal(scores[n0+1::2],np.load(MIX24/'local/panel.npz')['alias'][:,1]),'alternate PN')
    observed=clr26(scores[:,:11].astype(float))
    lens,shard=lens14.native_weights(q)
    W=np.load(AUX23/'local/panel.npz')
    risk=[];cuts=[];timeline=CUT26
    for h,l in enumerate(timeline+[40]):
        H=B17(slice26(old,slots,l))
        Y=np.stack([lens(H[:,p])for p in (0,3)]).astype(float)
        if l==40:
            a0=scores[:,:11];b0=Y[1]
            def rank(x):return np.where((x==x.max(1,keepdims=True)).sum(1)==1,x.argmax(1),-1)
            anchor=dict(err=float(abs(a0-b0).max()),agree=float((rank(a0)==rank(b0)).mean()))
            need(anchor['err']<=.15 and anchor['agree']>=.995,'anchor '+str(anchor))
        else:cuts.append(clr26(Y))
        if l==12:key=W['name12_W']@unit23(H[:n0,0].astype(float)).T
        if l in (5,12,20,27,30,33,34):risk.append(W['answer34_W']@unit23(H[:n0,3].astype(float)).T)
        log('transfer hs'+str(l),h+1,14)
    C=np.stack(cuts);P=np.load(F26/'local/panel.npz')
    actual=observed[:n0].reshape(453,2,2,11);alt=observed[n0:].reshape(164,2,11)
    # Training residual offset cancels exactly in held species contrasts.
    K=C[:,:,:n0].reshape(len(cuts),2,453,2,2,11)
    D=np.diff(K[:,1],axis=0).transpose(1,2,3,4,0)
    N=np.diff(K[:,0],axis=0,prepend=np.zeros_like(K[:1,0])).transpose(1,2,3,4,0)
    joined=np.concatenate([D,N],-1)
    arrays=dict(source=source,third=third,actual=actual,alt=alt,js=js)
    rows=[];cases=[]
    for a,reg in enumerate(('science','alias')):
        for change in (0,1):
            t=a^change;task=reg+('_cross'if change else '_same')
            target=actual[:,t,::-1];pred={}
            for tag,features in [('scalar',actual[...,None]),('through27',D[...,:4]),('through34',D[...,:7]),('through39',D),('timeline',joined),('wrong',joined)]:
                pred[tag]=np.stack([features[:,a,r]@P[task+'_'+str(r)+'_'+tag]for r in (0,1)],1)
            pred['zero']=np.zeros_like(target)
            arrays[task]=pred['timeline']
            pairs=pairing21(dict(a=names),range(453));i,j=pairs.T
            agg,counts=draws26(dict(a=names),pairs)
            raw=agg(np.column_stack([((X[i]-X[j]-target[i]+target[j])**2).mean((1,2)) for X in pred.values()]))
            for k,tag in enumerate(pred):
                stat=dict(task=task,method=tag,**counts);ci21(stat,'R',1-raw[:,k]/raw[:,-1])
                rows.append(stat)
    log('held contrasts',12,14)
    # Paired comparison: fixed original names versus common and historical Latin for exactly the same pairs.
    meta=dict(a=[names[j]for j in js]);pairs=pairing21(meta,range(len(js)));i,j=pairs.T
    historical=[v['alias'] for v in extra]
    tok=Tokenizer.from_file(str(grid.parent.MDL/'tokenizer.json'))
    def tokens(s):return tuple(tok.encode(s,add_special_tokens=False).ids)
    seq=[tokens(v['taxon']) for v in meta['a']]
    last=np.array([a0[-1]==tokens(k)[-1] for a0,k in zip(seq,historical)])
    word=np.array([v['taxon'].split()[-1]==v['alias'].split()[-1]for v in extra])
    i0,j0=js[i],js[j]
    S=actual[i0,0]-actual[j0,0]
    B=actual[i0,1,::-1]-actual[j0,1,::-1];T=alt[i,::-1]-alt[j,::-1]
    F=arrays['science_cross'][i0]-arrays['science_cross'][j0]
    sq=lambda x:(x*x).mean((1,2))
    raw=np.column_stack([sq(S),sq(B),sq(T),(S*B).mean((1,2)),(S*T).mean((1,2)),sq(F-B),sq(F-T)])
    triple={}
    for label,mask in [('all',i==i),('bothEpithet',word[i]&word[j]),('neitherEpithet',~word[i]&~word[j]),('neitherEnd',~last[i]&~last[j])]:
        if not mask.any():continue
        agg,counts=draws26(meta,pairs[mask]);a0,b0,t0,ab,at,e0,e1=agg(raw[mask]).T
        common=2*ab/(a0+b0);latin=2*at/(a0+t0);r=counts.copy()
        for k,v in [('common',common),('historical',latin),('gain',latin-common),('commonR',1-e0/b0),('historicalR',1-e1/t0)]:ci21(r,k,v)
        triple[label]=r
    for k,(r,s)in enumerate(pairs):
        cases.append(dict(A=extra[r]['taxon'],B=extra[s]['taxon'],altA=historical[r],altB=historical[s],commonA=meta['a'][r]['common'],
           commonB=meta['a'][s]['common'],family=meta['a'][r]['family'],genus=meta['a'][r]['genus'],epithets=int(word[r])+int(word[s]),
           S=raw[k,0],C=raw[k,1],T=raw[k,2],dotSC=raw[k,3],dotST=raw[k,4]))
    log('paired third names',13,14)
    # Frozen risk parameters; include only two standard name types.
    M=np.stack(risk).reshape(7,64,453,2,2);K0=key.reshape(64,453,2,2)
    Y=abs(M[-1]*K0).max((2,3));alerts={};fit=np.load(W26/'local/panel.npz')
    sel=np.arange(64);h=Y.argmax(1)
    for label,L in [('27',4),('33',6)]:
        params=fit['fit'+label].reshape(64,2,2,L+1)
        fitted=np.einsum('cnol,lcsno->csno',params[:,:,:,:L],M[:L])+params[:,None,:,:,L]
        for k,X in [('direct'+label,M[L-1]),('ridge'+label,fitted)]:
            V=abs(X*K0).max((2,3));rank=(V>=V[sel,h,None]).sum(1)
            alerts[k]=dict(top1=int((rank==1).sum()),top10=int((rank<=10).sum()),true=int((Y>.1).sum()),warn=int((V>.1).sum()),
                 hit=int(((Y>.1)&(V>.1)).sum()),mae=float(abs(V-Y).mean()))
            arrays[k]=V
    archive20(U26,**arrays,trueRisk=Y,pairs=pairs,raw=raw)
    log('warning',14,14)
    return dict(anchor=anchor,alerts=alerts,triple=triple,method='Reuse original 453 evaluation species from P4516, both old labels in forms 2 and 4. Historical alias on 164 by frozen P4524. No new selection or refit. Same model. The 164 are a subset and historical aliases may share endings. Interpret matched effects as descriptive diagnostics only.'),cases,rows

if __name__=='__main__':
    stage26(U26,repanel26,'Secondary stress test after observed P4525. Transfer exact timeline and early-risk coefficients frozen on 155 to 453 old evaluation species from disjoint training families. No new answers. Compare paired common vs third-name scores (164 P4524 aliases, template 2 replacing template 1). Same predictions for both, both orders opposite. Report terms by species epithet and terminal. Not an independent blind.',[P26,T26,F26,W26],['p4526_forecast.py','p4526_trace.py','p4516_data.py'])
