"""Test whether separability with both names supplied survives withholding names."""
from p4523_boundary import *

def scoremetrics23(V,owners):
    # V: output keys x queried names x frames. Rank across fitted selectors on the same input.
    i=np.arange(len(owners))
    true=V[owners,i]
    top=V.copy();top[owners,i]=-np.inf
    return true.min(1),top.max((0,2)),(true>top.max(0)+1.e-7).all(1)

def withheld23(q,log):
    items,qs,rows,ids,z,m,f,tr,te,lookup,extra,panel=data23(q)
    cache=np.load(AUX23/'local/panel.npz');p=np.load(A23/'local/panel.npz')
    n=len(ids);idx=np.arange(n);a,b0=p['pairs'].T;mask=p['stable']
    need(mask.sum()==48 and np.array_equal(cache['ids'],ids),'identities')
    alts=channels16(m)[2]
    sel=[i for i,v in enumerate(m['alt'])if v['kind']=='syn'and v['j']in te]
    meta=[m['alt'][i]for i in sel];owner=np.array([te.index(r['j'])for r in meta])
    need(len(owner)==242 and len(set(owner))==164,'alternate coverage')
    given={v[k] for v in m['a'] for k in ('taxon','common')}
    need(not given&{r['name'] for r in meta},'alias collision')
    get23=lambda v:np.array([i for i,k in enumerate(owner)if k==v])
    out=[];cases=[];ar={};test64=defaultdict(dict);test453={};checks={}
    for it,(name,l,pos) in enumerate([('name12',12,0),('answer34',34,3)]):
        fn=f'hs{l}.npy'
        for d in [DG,OD,RD,D16,D21]:files15(d,[fn])
        raw=po.load15(qs,l).reshape(-1,2,2,4,5120)
        A=unit23(B17(raw[:,:,:,pos]).astype(float))
        H=join16(m,l)
        NP=po.combine15(rows,np.load(D21/fn),np.load(RD/fn)).reshape(n,3,2,4,5120)
        B=unit23(B17(NP[:,1:,:,pos]).astype(float))
        held=unit23(B17(H[f[te][:,:,[2,3,4]],pos]).transpose(0,2,1,3).astype(float))
        ctrl=A[lookup[tr]].reshape(-1,5120)
        outside=sorted(set(range(2055))-set(ids))
        for mode,cols in [('science',[0]),('common',[1]),('dual',[0,1])]:
            X=A[ids][:,:,cols].reshape(-1,5120)
            Y=np.repeat(np.eye(n),2*len(cols),0)
            W,err=fit_address23(np.vstack([X,ctrl]),np.vstack([Y,np.zeros((len(ctrl),n))]))
            if mode=='dual':need(abs(W-cache[name+'_W']).max()<1e-7,'same W')
            # Evaluate switched order only for the target; protection all other available prompts.
            V=probe23(W,B);ar[mode+name]=V
            test64[mode][name]=(V,probe23(W,held),probe23(W,A[outside]))
            checks[mode+name]=err
        log('withheld '+name,1+it*2,5)
        # Separate bank of 453 outputs trained on both original names under both NP layouts.
        X=A[lookup[te]].reshape(-1,5120);Y=np.repeat(np.eye(len(te)),4,axis=0)
        U,err=fit_address23(np.vstack([X,ctrl]),np.vstack([Y,np.zeros((len(ctrl),len(te)))]))
        checks['bank'+name]=err
        E=unit23(B17(H[alts[sel],pos]).astype(float))
        V=probe23(U,E)
        test453[name]=V
        test453['old'+name]=probe23(U,held[owner]).reshape(len(te),len(owner),-1)
        log('alternate '+name,2+it*2,5)
    for mode,bank in test64.items():
        bank['product']=tuple(x*y for x,y in zip(bank['name12'],bank['answer34']))
        for method,(V,T,E) in bank.items():
            # Exclude self; old forms of the 63 training competitors are exact zeros.
            P=np.abs(V).max((2,3));P[idx,idx]=0
            mx=np.maximum.reduce([P.max(1),np.abs(T).max((1,2,3)),np.abs(E).max((1,2,3))])
            P=V.max((2,3));P[idx,idx]=-np.inf
            signed=np.maximum.reduce([P.max(1),T.max((1,2,3)),E.max((1,2,3))])
            for k,s in enumerate(SOURCES):
                target,_,win=scoremetrics23(V[:,:,:,k],idx)
                sep=target>signed+1.e-7
                strict=(target>=.5)&(mx<=.1)
                out.append(dict(bank=64,fit=mode,method=method,test=s,n=n,allFirst=int(win.sum()),
                    minimumHalf=int((target>=.5).sum()),medianMin=float(np.median(target)),separated=int(sep.sum()),protected=int(strict.sum()),
                    stablePairs=int((mask&strict[a]&strict[b0]).sum()),strictInputs='order_switched'))
    test453['product']=test453['name12']*test453['answer34']
    test453['oldproduct']=test453['oldname12']*test453['oldanswer34']
    # Surface baseline over exactly the same candidate identities.
    def grams(s):
        s='.'+s.lower()+'.'
        return {s[j:j+n]for n in (2,3)for j in range(len(s)+1-n)}
    def sim(x,y):return len(x&y)/np.sqrt(len(x)*len(y))
    gallery=[[grams(m['a'][u][k])for k in ('taxon','common')]for u in te]
    lex=np.array([[max(sim(grams(row['name']),s)for s in pair) for row in meta] for pair in gallery])
    test453['spelling']=lex[...,None]
    for method,V in test453.items():
        ar['syn_'+method]=V
        target,rival,win=scoremetrics23(V,owner)
        for i,r in enumerate(meta):
            cases.append(dict(method=method,taxon=r['taxon'],name=r['name'],family=r['family'],sameGenus=r['sameGenus'],
                sharedTax=r['sharedTax'],sharedCommon=r['sharedCommon'],minTarget=target[i],maxRival=rival[i],allFirst=bool(win[i])))
        for label,sub in [('all',np.ones(len(meta),bool)),('changed',np.array([v['sameGenus']=='False'for v in meta])),
                ('noTokens',np.array([int(v['sharedTax'])+int(v['sharedCommon'])==0 for v in meta]))]:
            group=sorted(set(owner[sub].tolist()))
            complete=[win[get23(i)[sub[get23(i)]]].all()for i in group]
            out.append(dict(bank=453,fit='dual',method=method,test=label,n=int(sub.sum()),allFirst=int(win[sub].sum()),
                minimumHalf=int((target[sub]>=.5).sum()),medianMin=float(np.median(target[sub])),separated='',protected='',stablePairs='',
                strictInputs=str(sum(complete))+'/'+str(len(group))))
    archive20(AL23,**ar,owner=owner,sel=sel,train=tr,test=te)
    log('scored',5,5)
    return dict(checks=checks,notes='Exploratory, conditional. First means the correct key ranks uniquely first on each prompt among all keys. Different from within-key separation, which requires minimum target > maximum signed other. 64-bank target PN orders only; other 63 PN, 453 all 3 newer plus 1991 old forms. Third aliases are not used to fit the 453 bank, but are pre-exposed in P4521. Old rows are corresponding known names on 3 held forms x 2 names, repeated per alternate, so use strictInputs per species counts. All alias forms have only three distinct name prefixes. No alias fit or candidate selection.'),cases,out

AL23=ROOT23/'alias_fixed'
if __name__=='__main__':
    stage23(AL23,withheld23,'Exploratory mandatory confound of 64/64 within-key rank separation. Freeze hs12 name and hs34 answer with exactly the 163 training backgrounds. Hide one name for all 64 identities. Separately train a 453-identity bank with old names. Test unrelated-to-fit alternative scientific names (242, 164 species); max of character bigram/trigram set cosines against original two strings, ties fail. Report all forms, no common-token subset, changed genus. No tuning, no novelty claim on taxa. Require stable first place beyond spelling under no token overlap to consider semantic addressing.',[AUX23],['p4523_boundary.py','p4523_risk.py','p4523_address.py'])
