"""Do the learned name maps distinguish individual same-color species? Not an edit."""
from p4520_mapping_fixed import *
def guard20(q,log):
    m,p,h,tr,te=addresses19()
    V=np.load(F20/'local/panel.npz')
    R=np.load(M20/'local/panel.npz')
    record=book(M20);names=record['order']
    tags=['hs29','hs29Fit','hs29Wrong','hs12','hs12Fit','embedding','nativeV','combined','combinedFit']
    census=np.load(P19/'local/panel.npz')['ij']
    ref={v:j for j,v in enumerate(te)}
    u,w=np.vectorize(ref.__getitem__)(census).T
    parents=readcsv16(P19)[:len(u)]
    need(all(m['a'][j]['taxon']==s['A']and m['a'][b0]['taxon']==s['B']for (j,b0),s in zip(census,parents)),'rows')
    masks={key:np.array([key=='all' or x[key]=='True' for x in parents])for key in ['all','stable','strict']}
    aliases=[a for a in m['alt']if a['j']in te and a['kind']=='syn']
    a0=np.array([ref[x['j']]for x in aliases])
    rows=[];summary=[]
    other=peer20(m,tr)
    for k,tag in enumerate(tags):
        col=names.index(tag);sci=R['science'][:,col,0];rev=R['common'][:,col,0]
        success=(sci==1).all(1)&(rev==1).all(1);allAlias=success.copy()
        np.logical_and.at(allAlias,a0,(R['syn'][:,col,0]==1).all(1))
        covered=np.unique(a0)
        # A single input scientific key is transformed across registers only, using training pairs.
        fit=tag.endswith('Fit');wrong=tag.endswith('Wrong')
        name=tag.removesuffix('Fit').removesuffix('Wrong')
        methods=['query27','nativeV'] if name=='combined' else [name]
        sim=np.zeros((len(te),2,len(te),2,2))
        for a in methods:
            x=V[a][h].astype(float);means=x[tr].mean(0)
            X=x-means
            X/=np.maximum(np.linalg.norm(X,axis=-1,keepdims=True),1.e-15)
            for d in [0,1]:
                src=X[te,0,d]
                for t in [0,1]:
                    for b0 in [0,1]:
                        z=src
                        if t and (fit or wrong):
                            Y=X[tr,t,b0]
                            z=bridge20(src,X[tr,0,d],Y[other]if wrong else Y)
                        sim[:,d,:,t,b0]+=(z@X[te,t,b0].T)/len(methods)
        idx=np.arange(len(te))
        for d in [0,1]:
            mat=sim[:,d,:,1,1-d];mx=mat.max(1)
            need(np.allclose((mat[idx,idx]==mx)/(mat==mx[:,None]).sum(1),sci[:,d]),'matching '+tag)
        own=sim[idx,:,idx].min((1,2,3));sim[idx,:,idx]=-np.inf
        rival=sim.max((1,2,3,4));possible=own>rival
        pair=success[u]&success[w]
        leak=np.maximum(abs(sim[u,:,w]).max((1,2,3)),abs(sim[w,:,u]).max((1,2,3)))
        joint=(np.minimum(own[u],own[w])>=.5)&(leak<=.1)
        for group,mask in masks.items():
            count=pair&mask
            summary.append(dict(method=tag,scope=group,n=int(mask.sum()),species=int(success.sum()),eligible=len(covered),completeAlias=int(allAlias[covered].sum()),
                rankPairs=int(count.sum()),genera=len({r['genus']for z,r in zip(count,parents)if z}),families=len({r['family']for z,r in zip(count,parents)if z}),
                local=int(joint[mask].sum()),possible=int(possible.sum()),marginPairs=int((possible[u]&possible[w]&mask).sum())))
        for j,v in enumerate(parents):
            rows.append(dict(method=tag,A=v['A'],B=v['B'],stable=v['stable'],strict=v['strict'],ranked=bool(pair[j]),minA=own[u[j]],minB=own[w[j]],peer=leak[j],passPair=bool(joint[j])))
        log(tag,k+1,len(tags))
    need(next(v for v in summary if v['method']=='combined' and v['scope']=='all')['rankPairs']==77,'P4519')
    return dict(primary='hs29Fit',posthoc=['hs12','hs12Fit'],limits='Supervised route across register by external probe. Same initial scientific key used for the two test systems. Conditional diagnostic, no intervention.'),rows,summary
if __name__=='__main__':
    stage20(N20,guard20,dict(common=SPEC20,detail='Both directions and both layouts correct with unique top. Variant check adds all eligible alternative scientific forms and counts only covered species. Fixed local overlap gate .5 and abs .1, plus threshold possibility across all 452 others. Transform same scientific key for external cross-register comparison using discovery mapping only. No target from genus or label.'),[M20,F20],['p4520_mapping_fixed.py','p4520_features.py','p4520_account.py'])
