"""Same-color risk forecasting on the old path, matched aliases and cross-name negative checks."""
from p4544_base import *
SPEC=dict(SCOPE44,
 question='Post-hoc exploratory new scoring. Can a B0 approximation with the true later layers forecast damage to a same-reference neighbor from W? Not a weight edit or an efficient end-to-end algorithm. No tuning or model selection. Original winner used without reference labels. Restrict loss evaluation to naturally correct directions after risk computation.',
 method='Evaluate all 276 same-reference alias pairs paired both ways. Fixed decision if original winner ties or loses to its strongest rival under the approximation. Compare continuous rival-minus-original scores by AUROC, plus top decile precision (fractional boundary ties). Baseline unmodified confidence. Sparse predictors need observed intermediate P. Absolute predictors reconstruct block 0 from the name embeddings, the known intervention mask and context, then run the rest. Error counts too small for safe threshold selection. Matched 52 pairs distinct reference: directly transfer predicted centered shift from other name and compare to zero and oracle W shift from other name, both orders. No claim of identity-aligned training.')
def run(d,store):
    X,raw,ix,u,j,ids,end,diff,same,tok=layout42();m=X['meta']
    z=np.load(D/'predict/local/intervene.npz');prev=np.load(SRC43/'frame/local/intervene.npz')
    lookup={v:i for i,v in enumerate(raw[:-4])}
    q=np.array([s for s in range(413)if 8*s in lookup and 8*s+4 in lookup])
    item=np.array([lookup[i] for i in (8*q[:,None]+np.arange(8)).ravel()]).reshape(-1,2,2,2)
    subj=m['subject'][ix[item]]
    require(len(q)==52 and (subj==subj[:,:1,:1]).all(),'species')
    g=m['genus'][ix[item[:,0,0,0]]];f=m['family'][ix[item[:,0,0,0]]]
    agg=group(f,g);rows=[];other=[];rawrisk=[]
    for mode in ['native','read']:
        L=center(z[mode][:,:,:11].astype(float));F=L[:,0];W=L[:,1];target=W-F
        states=dict(base=F,frame=L[:,4],top=L[:,6],last=L[:,9],topAll=L[:,13],topState=L[:,14],lastState=L[:,15],
                    frameState=center(prev[mode][:,11,:11].astype(float)),otherNameOracle=W)
        start=win(F);changed=win(W)!=start
        for name,v in states.items():
            risk=np.where(np.arange(11)==start[:,None],-np.inf,v).max(-1)-v[np.arange(len(v)),start]
            for order in [0,1]:
                if name!='otherNameOracle':
                    ab=np.flatnonzero((np.arange(len(ix))<2996)&(raw>=413*8)&(raw%8//4==1)&(raw%4//2==order)).reshape(-1,2)
                    require(len(ab)==276,'same')
                    ok=start[ab]==m['gold'][ix[ab]]
                    p=risk[ab];bad=changed[ab]&ok;warn=(p>=0)&ok
                    yes=p[bad];no=p[ok&~bad]
                    auc=((yes[:,None]>no)+.5*(yes[:,None]==no)).mean() if yes.size else ''
                    n=int(np.ceil(ok.sum()/10));threshold=np.sort(p[ok])[-n]
                    weight=(p>threshold)*1.+(p==threshold)*(n-((p>threshold)&ok).sum())/((p==threshold)&ok).sum()
                    row=dict(mode=mode,order=order,model=name,pairs=len(ab),n=int(ok.sum()),damage=len(yes),alert=int(warn.sum()),caught=int((warn&bad).sum()),
                        falseAlarm=int((warn&~bad).sum()),auc=auc,decile=n,decileHits=float(weight[bad].sum()),bothOK=int(ok.all(1).sum()),
                        pairDamage=int((ok.all(1)&bad.any(1)).sum()),pairCaught=int((ok.all(1)&bad.any(1)&warn.any(1)).sum()))
                    rows.append(row)
                    for a in ab.ravel():rawrisk.append(dict(mode=mode,order=order,model=name,qid=ids[a],peer=ids[a^1],start=start[a],correct=int(start[a]==m['gold'][ix[a]]),score=risk[a],W=win(W[a])))
                for reg in [0,1]:
                    here=item[:,reg,order];diff0=target[here];E=sq(diff0).mean(1)
                    direct=sq(diff0-(v-F)[here]).mean(1)
                    opposite=sq(diff0-(v-F)[item[:,1-reg,order]]).mean(1)
                    row=dict(mode=mode,order=order,targetReg=reg,model=name,n=len(q),genera=len(set(g)),families=len(set(f)))
                    ratios(row,agg,within=(E-direct,E),cross=(E-opposite,E))
                    other.append(row)
    for name,rr in [('risk',rows),('byDirection',rawrisk),('matched',other)]:check41(d,name+'.csv',rr,store)
    print('same color and matched',len(rows),len(other))
if __name__=='__main__':
    calc(protocol('guard',SPEC,['guard'],['predict','accuracy']),run)
