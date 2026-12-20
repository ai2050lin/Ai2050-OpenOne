"""Retrospective held-frame address test only. No hook, weight edit, or target selector at inference."""
from p4521_coverage import *
from p4516_data import join16
B21=ROOT21/'neighbor'
K21=ROOT21/'select'
def select21(q,log):
    items,qs,rows,ref,ids,z=stack21(q)
    meta=dict(a=[items[k]for k in ids])
    u=np.array([(j,k) for j,k in pairing21(meta,range(len(ids)))if meta['a'][j]['gold']==meta['a'][k]['gold']])
    w=winner15(z,q);y=np.array([r['gold']for r in meta['a']])
    correct=(w==y[:,None,None]).all((1,2))
    m,prior,f,p,h,tr,te=data21()
    need(len(set(r['code'] for r in meta['a'])&set(r['code']for r in m['a']))==0,'disjoint')
    allm=meta['a']+[m['a'][j]for j in te];n=len(ids)
    checks={};cases=[];summary=[];save0={}
    def unit(x):
        return x/np.linalg.norm(x,axis=-1,keepdims=True)
    for kk,l in enumerate([27,34]):
        fn=f'hs{l}.npy'
        for d in [DG,RD,OD,D16,D21]:files15(d,[fn])
        raw=po.load15(qs,l).reshape(-1,2,2,4,5120)[ids]
        A=unit(B17(raw[:,:,:,3]).astype(float))
        ext=po.combine15(rows,np.load(D21/fn),np.load(RD/fn)).reshape(n,3,2,4,5120)
        B=unit(B17(ext[:,:,:,3]).astype(float))
        outside=unit(B17(join16(m,l)[f[te][:,:,[2,3,4]],3]).transpose(0,2,1,3).astype(float))
        held=np.concatenate([B,outside],0)
        for mode in ['science','dual','centroid','uniform']:
            label=str(l)+'_'+mode
            X=A[:,:,:1]if mode=='science'else A
            X=X.reshape(n,-1,5120)
            count=X.shape[1]
            if mode=='uniform':
                vals=np.ones((n,len(held),3,2));checks[label]=dict(rank=0)
            else:
                Z=X.reshape(-1,5120);Y=np.repeat(np.eye(n),count,0)
                if mode=='centroid':
                    W=X.mean(1);W=W/(W*W).sum(1,keepdims=True)
                    checks[label]=dict(rank=int(np.linalg.matrix_rank(W)))
                else:
                    gram=Z@Z.T
                    W=(np.linalg.solve(gram,Y).T@Z)
                    err=float(abs(Z@W.T-Y).max());need(err<1.e-7,'fit')
                    checks[label]=dict(rank=int(np.linalg.matrix_rank(gram)),condition=float(np.linalg.cond(gram)),error=err)
                checks[label]['normMedian']=float(np.median(np.linalg.norm(W,axis=1)))
                save0[label+'Weights']=W
                vals=(W@held.reshape(-1,5120).T).reshape(n,len(held),3,2)
            save0[label]=vals
            diag=vals[np.arange(n),np.arange(n)]
            strength=diag.min((1,2));rival=np.abs(vals).max((2,3));rival[np.arange(n),np.arange(n)]=-np.inf
            outsideMax=rival[:,n:].max(1)
            bad=rival.max(1);idx=rival.argmax(1)
            a,b0=u.T;peer=np.maximum(rival[a,b0],rival[b0,a])
            target=np.minimum(strength[a],strength[b0])
            both=target>=.5;safe=peer<=.1;ok=both&safe
            glob=np.maximum(bad[a],bad[b0]);joint=both&(glob<=.1)
            for r,(i,j)in enumerate(u):
                cases.append(dict(layer=l,method=mode,A=allm[i]['taxon'],B=allm[j]['taxon'],stable=bool(correct[i]and correct[j]),
                    minA=strength[i],minB=strength[j],aToB=rival[i,j],bToA=rival[j,i],peer=peer[r],worstA=bad[i],worstB=bad[j],
                    taxonA=allm[idx[i]]['taxon'],taxonB=allm[idx[j]]['taxon'],outsideA=outsideMax[i],outsideB=outsideMax[j],
                    passPair=bool(ok[r]),passGlobal=bool(joint[r])))
            for scope,mask in [('all',np.ones(len(u),bool)),('ten',correct[a]&correct[b0])]:
                summary.append(dict(layer=l,method=mode,scope=scope,n=int(mask.sum()),both=int(both[mask].sum()),peerSafe=int(safe[mask].sum()),local=int(ok[mask].sum()),
                   inside=int((both&(np.maximum(rival[a,:n].max(1),rival[b0,:n].max(1))<=.1))[mask].sum()),
                   outside=int((both&(np.maximum(outsideMax[a],outsideMax[b0])<=.1))[mask].sum()),
                   globalOK=int(joint[mask].sum()),medianMin=np.median(target[mask]),medianPeer=np.median(peer[mask]),medianWorst=np.median(glob[mask])))
        log('hs'+str(l),kk+1,2)
    archive20(K21,pairs=u,test=te,**save0)
    return dict(checks=checks,limit='Descriptive upper access with supervised reference names, no weight edit. Only final read position tested. Within-set negatives exposed on 2 training frames; external 453 species absent from the fit. No independent alias for dual.'),cases,summary
if __name__=='__main__':
    stage21(K21,select21,'Post hoc after hs27 global ranking. Ask if high rank means continuous selection. Fixed prior gate min target .5 and abs peer .1 both directions, additionally every other 63 and 453 absent-from-fit species across both names x three different frames. Primary hs27 last before answer, hs34 fixed comparison. Normalize raw vectors, fit minimum-Frobenius linear scorer exactly to 64 identity indicators from two old frames on scientific names only or both names. Dual centroid and uniform controls. No name, answer, query index, species, position or reference used as features at scoring. Every input receives every output. No extrapolation to other positions or organs.',[G21,C21,B21],['p4521_coverage.py','p4521_roster.py','p4521_capture.py','p4515_order.py','p4516_data.py'])
