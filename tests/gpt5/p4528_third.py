"""Use already captured third names to change only the scientific register for 164 species.
Test frozen transfer without refitting, reducing roster, or recalibrating centering."""
import p4524_base
from p4528_base import *
U28=R28/'third'
def third28(q,log):
    m,t,correct,get=bank27(q);a,_,ix,_,_,_,te=data21()
    rows=m['a'];pos={v['taxon']:i for i,v in enumerate(rows)}
    other=readcsv16(MIX24)
    who=np.array([pos[v['taxon']]for v in other]);n=len(rows)
    need(len(who)==len(set(who))==164 and min(who)>=1323,'old')
    slots=np.array([a['ids'][v['alias'],form]for v in other for form in (2,4)])
    orig=ix[te][:,:,[2,4]]
    need(np.array_equal(slots,panel28(U26)['third'].reshape(-1)),'historical alignment')
    before=winner15(slice26(a,orig[who-1323].ravel()).reshape(-1,2,2,16),q)
    after=winner15(slice26(a,slots).reshape(-1,2,16),q)
    gold=np.array([inv.HUES.index(rows[i]['color'])for i in who])
    right=(after==gold[:,None]).all(1);six=right&correct[who]
    need(np.array_equal((before==gold[:,None,None]).all((1,2)),correct[who]),'strict colors')
    repl=[dict(rows[i],taxon=v['alias'])for i,v in zip(who,other)]
    need(len(set(v['taxon'] for v in repl))==164 and not {v['taxon']for v in repl}&{v['taxon']for v in rows},'duplicate labels')
    alt=dict(a=repl,seq=seqs27(repl))
    # Single scientific register replaced. All common-name representations remain unchanged.
    methods=['chars','lexical','reference','candidate']
    beta=coeff28();co=panel28(M27)['coeff'][[METHODS27.index(k)for k in ['chars','lexical','combined','combined']]]
    f=panel28(F28);C=f['centered'];N=f['norms'];R=f['rms']
    X=lex27(m,0);H=lex27(alt,0);Y=lex27(m,1);V=lex27(t,1);T=lex27(t,0)
    current=np.zeros((4,2,n,n));added=np.zeros((4,2,len(who),n))
    for k,key in enumerate(LEX27):
        if not co[:,k].any():continue
        bias=kernel27(Y[key],T[key]).mean(1);grand=kernel27(T[key],V[key]).mean()
        for x,M in ((X,current),(H,added)):
            A=kernel27(x[key],Y[key])-bias[None,:]-kernel27(x[key],V[key]).mean(1)[:,None]+grand
            for j in np.flatnonzero(co[:,k]):M[j]+=co[j,k]*A
    log('labels',1,10)
    for k,(tag,l,p)in enumerate(SITES27):
        mu=unit23(state27(t,l,p)).mean(0)
        P=unit23(get(l,p)[:,1])-mu[1]
        X0=unit23(B17(slice26(a,slots,l)[:,p]).astype(float).reshape(-1,2,5120))-mu[0]
        for o in (0,1):
            s=1-o;w=R[k,0,o]*R[k,1,s]
            current[2,o]+=C[k+1,o]
            current[3,o]+=C[k+1,o]*w/(N[k,:,0,o,None]*N[k,None,:,1,s])
            G=beta[8+k]*(X0[:,o]@P[:,s].T)
            added[2,o]+=G
            added[3,o]+=G*w/(np.linalg.norm(X0[:,o],axis=1)[:,None]*N[k,None,:,1,s])
        log(tag,k+2,10)
    r=panel28(N28);d=panel28(D28)
    suite={};cases=[];summary=[];pan=dict(who=who,before=before,after=after)
    epithet=np.array([v['taxon'].split()[-1].lower()==v['alias'].split()[-1].lower() for v in other])
    for k,key in enumerate(methods):
        scores=current[k];prior=ranks28(scores);need(np.array_equal(prior,r['full_'+key]),'unchanged labels '+key)
        scores[:,who,:]=added[k]
        changed=ranks28(scores)
        origWin=(prior==1).all((0,2));newWin=(changed==1).all((0,2))
        untouched=np.ones(n,bool);untouched[who]=False
        need(np.array_equal(changed[:,untouched,0],prior[:,untouched,0]),'query invariance')
        pan[key]=changed
        suite[key]=dict(earlier=int(origWin[who].sum()),later=int(newWin[who].sum()),
            both=int((origWin[who]&newWin[who]).sum()),alsoCorrect=int((origWin[who]&newWin[who]&six).sum()),
            unaffectedLost=int((untouched&origWin&~newWin).sum()),unaffectedAdded=int((untouched&~origWin&newWin).sum()),
            lost20Recovered=int((d['A_lost']&newWin[:895]).sum()),recovered54=int((d['A_base']&~d['A_lost']&newWin[:895]).sum()))
        for cat,mask in [('all',epithet|~epithet),('sameEpithet',epithet),('changedEpithet',~epithet)]:
            selected=who[mask];s=origWin[selected];v=newWin[selected]
            stats=dict(method=key,scope=cat,n=len(s),families=len({rows[j]['family']for j in selected}),earlier=int(s.sum()),later=int(v.sum()),
               both=int((s&v).sum()),sixRight=int(six[mask].sum()),joint=int((six[mask]&s&v).sum()))
            fam=[rows[j]['family']for j in selected];draw=draw14(fam)
            ci21(stats,'change',(draw@(v.astype(float)-s))/draw.sum(1))
            summary.append(stats)
        for j,u in enumerate(who):
            v=rows[u]
            cases.append(dict(method=key,code=v['code'],taxon=v['taxon'],historical=repl[j]['taxon'],common=v['alias'],family=v['family'],
                sameEpithet=epithet[j],oldWorst=prior[:,u].max(),newWorst=changed[:,u].max(),
                sixRight=six[j],both=origWin[u]&newWin[u],reference=v['color'],before=names16(before[j].ravel()),after=names16(after[j])))
        log(key,k+7,10)
    archive20(U28,**pan)
    return dict(results=suite,names=len(who),correct=int(six.sum()),limit='Observed P4524 subset, post hoc fixed transfer on P4516 forms 2 and 4, not independent. Historical names may retain epithets or be unfamiliar. All other candidates preserved. No editing.'),cases,summary
if __name__=='__main__':
    stage28(U28,third28,'Post hoc stress test for apparent gains of norm correction. Change only 164 scientific names to historical aliases from P4524 using the P4526 alignment for templates 2 and 4. Fixed 1776 list, same frozen coefficients and original development means. Require both directions x two layouts for each roster and separately all six unique original answers. No new fitting.',[F28,N28,D28])
