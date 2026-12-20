"""Fixed radial normalization on evaluation and development fields, no refit."""
import p4524_base
from p4528_base import *
def geometry28(q,log):
    f=panel28(F28);C=f['centered'];N=f['norms'];R=f['rms'];e=panel28(E27)
    M=C[0].copy();W=C[0].copy()
    for k in range(5):
        for o in (0,1):
            m=R[k,0,o]*R[k,1,1-o]
            W[o]+=C[k+1,o]*m/(N[k,:,0,o,None]*N[k,None,:,1,1-o])
            M[o]+=C[k+1,o]
        log(LABEL28[k+1],k+1,8)
    methods=dict(reference=M,candidate=W,hiddenOnly=W-C[0])
    allr={'chars':e['chars_rank'],'lexical':e['lexical_rank']}
    families=[v['family']for v in meta28()];groups={'A':np.arange(895),'B':np.arange(895,1776),'full':np.arange(1776)}
    rows=[];cases=[];checks={};data={};flags={}
    for h,(name,ids)in enumerate(groups.items()):
        compare={k:ranks28(area28(S,ids))for k,S in methods.items()}
        if name=='full':
            compare.update(allr)
            need(np.array_equal(compare['reference'],e['combined_rank']),'rank')
        if name=='A':
            prior=panel28(B27)
            for k in allr:compare[k]=prior[k+'_rank']
        ok={k:(v==1).all((0,2))for k,v in compare.items()}
        draws=draw14([families[t]for t in ids]);draws/=draws.sum(1,keepdims=True)
        win=ok['candidate'];base=ok['reference'];previous=ok['reference']&f['correct'][ids]
        flags[name]=dict(raw=int(base.sum()),candidate=int(win.sum()),common=int((win&base).sum()),
           wins=int((win&~base).sum()),losses=int((base&~win).sum()),joint=int((win&f['correct'][ids]).sum()),jointLost=int((previous&~win).sum()))
        if name!='B':checks[name+'preserve']=not bool((previous&~win).any())
        for k,T in compare.items():
            x=ok[k]
            row=dict(roster=name,method=k,eligible=len(x),hits=int(x.sum()),single=int((T==1).sum()),
              worstMedian=float(np.median(T.max((0,2)))),joint=int((x&f['correct'][ids]).sum()))
            ci21(row,'rate',draws@x);ci21(row,'gain',draws@(win.astype(float)-x))
            if name!='B'and k in ('reference','chars','lexical'):checks[name+k]=bool(row['gain']>=.05 and row['gainLo']>0)
            rows.append(row)
            data[name+'_'+k]=T
        log(name,h+6,8)
    pair={}
    for key in ('all_same','all_different','strong_same','strong_different','weak_same','weak_different'):
        selected=e['pairs'][e[key]]
        for model in ('reference','candidate','hiddenOnly','chars','lexical'):
            y=(data['full_'+model]==1).all((0,2))
            valid=(y&f['correct'])[selected].all(1)
            meta=meta28()
            tally=count27(meta,selected[valid])
            pair.setdefault(key,{})[model]=tally
            if model=='candidate' and key.startswith('strong'):checks[key]=tally['genera']>=20 and tally['families']>=10
    for i,v in enumerate(meta28()):
        cases.append(dict(code=v['code'],taxon=v['taxon'],alias=v['alias'],cohort=v['source'],correct=f['correct'][i],
           **{k:int(data['full_'+k][:,i,:].max())for k in ('reference','candidate','hiddenOnly','chars','lexical')}))
    archive20(N28,**data)
    return dict(gates=checks,passed=all(checks.values()),summary=flags,pairs=pair,limit='No sign or site selection. Weight per site is training RMS product times original coefficient. Only the hidden blocks of the existing combined score are rescaled. HiddenOnly uses those frozen coefficients, not a refit.'),cases,rows
if __name__=='__main__':
    stage28(N28,geometry28,SPEC28['candidate'],[F28])
