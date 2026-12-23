"""Evaluate differences in prediction and conditional causal replacement on the full frozen downstream path."""
import p4548_base  # Load all historical dependencies before entering the metrics stack.
from p4548_gate import *
def run(d,store):
    X,raw,ix,u,j,ids,end,diff,same,tok=layout42();m=X['meta']
    z=np.load(D/'joint/local/intervene.npz');ref=np.load(SRC43/'replay/local/intervene.npz')
    require(np.array_equal(z['ix'],ix) and np.array_equal(z['raw'],raw),'axes')
    for k in ['native','V28','V30']:require(np.array_equal(z[k][:,[0,1,2,3,7]],ref[k][:,[0,1,2,3,12]]),k)
    T=z['traces'].astype(float)
    obs={k:measure(unpack(z[k]))for k in ['V28','V30']}
    for j in [1,4,8,11]:
        obs['hs'+str(j)]=T[j-1].sum(1)
    obs['hs12']=z['mid'].astype(float)
    L={k:center(z[k][:,:,:11].astype(float))for k in ['native','read']}
    for k,v in L.items():obs[k]=measure(v)
    gold=m['gold'][ix];names=ARMS48
    scores=[];harm=[];gain=[];example=[];interactions=[]
    checks=comparisons+[('V484',k)for k in ['Vrow','Vroll','Vrest','V210','V639']]+[('s484','low484_trueIDs'),('s484','low484_trueAmp')]
    for rec,ab,agg in cohorts(m,ix,raw):
        for mode,vals in obs.items():
            means=vals[ab].mean(1)
            err=means[:,:,0].T
            f=err[0];p=err[2]
            for i,key in enumerate(names):
                row=dict(**rec,mode=mode,arm=key)
                ratios(row,agg,R=(f-err[i],f),overP=(p-err[i],p),energy=(means[:,i,1],f))
                scores.append(row)
            for a,b in checks:
                advantage=err[names.index(b)]-err[names.index(a)]
                row=dict(**rec,mode=mode,arm=a,control=b)
                ratios(row,agg,R=(advantage,f),overP=(advantage,p))
                gain.append(row)
        for mode,v in L.items():
            choices=win(v)[ab];a0=choices[:,:,0];ref0=gold[ab]
            right=a0==ref0;both=right.all(1);wc=choices[:,:,1]!=a0
            interact=v[:,1]-v[:,19]-v[:,21]+v[:,2]
            row=dict(**rec,mode=mode)
            ratios(row,agg,add=(sq(v[:,1]-v[:,2])[ab].mean(1)-sq(interact)[ab].mean(1),sq(v[:,1]-v[:,2])[ab].mean(1)))
            interactions.append(row)
            for i,name in enumerate(names):
                a=choices[:,:,i];lost=right&(a!=ref0)
                row=dict(**rec,mode=mode,arm=name,correct=int(right.sum()),lost=int(lost.sum()),both=int(both.sum()),pairLoss=int((both&lost.any(1)).sum()),flips=int((a!=a0).sum()),targetChanges=int(wc.sum()),matched=int(((a==choices[:,:,1])&wc).sum()),extra=int(((a!=a0)&~wc).sum()))
                if rec['pool']=='primary':
                    dv=v[:,i]-v[:,0];idx=np.arange(len(raw))
                    change=(dv[idx,gold[idx^1]]-dv[idx,gold])[ab]
                    ratios(row,agg,margin=(change.mean(1),np.ones(len(ab))))
                    row.update(toward=int((change>0).all(1).sum()),bothTurn=int((both&(a==ref0[:,::-1]).all(1)).sum()))
                else:row.update(margin='',marginLo='',marginHi='',toward='',bothTurn='')
                harm.append(row)
    for x in np.flatnonzero((ids==1010)&(ids[np.arange(len(ids))^1]==4458)):
        for n in [x,x^1,x^2,x^3]:
            for i,k in enumerate(names):
                example.append(dict(qid=ids[n],arm=k,whiteGreen=L['native'][n,i,9]-L['native'][n,i,4],read=L['read'][n,i,9]-L['read'][n,i,4]))
    for k,v in [('scores',scores),('gain',gain),('harm',harm),('examples',example),('interaction',interactions)]:
        check41(d,k+'.csv',v,store)
    print(len(scores),len(gain),len(harm),len(example),flush=True)
if __name__=='__main__':
    calc(protocol('scores',dict(SPEC48,extra='overP=1-SSE(method,W)/SSE(P,W), R uses F denominator. Additivity YW-Y484-Yrest+YP scaled by W-P. Raw group tie as abstain. PairLoss among both baseline correct. Output is a first-token restriction.'),['geometry','gate','scores'],['basis','joint','geometry']),run)
