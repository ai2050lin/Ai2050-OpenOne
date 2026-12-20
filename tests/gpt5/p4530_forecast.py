"""Early warnings at 164 targets. Enumerate all real contenders at each cutoff anew."""
import p4524_base
from p4530_base import *
def flags30(x,y,owner,same,gen):
    witness=[]
    for i in range(164):
        p=np.flatnonzero(owner==i);a=x[i];b=y[i]
        imp=np.minimum(a[:,None]-a[p],b[:,None]-b[p])
        imp[p]=-np.inf
        alerts=[]
        for t in [np.ones(len(a),bool),same[i]&gen[i]]:
            z=np.where(t[:,None],imp,-np.inf)
            q,k=np.unravel_index(z.argmax(),z.shape)
            alerts.append([p[k],q,z[q,k] if np.isfinite(z[q,k])else -1.e8])
        witness.append(alerts)
    return np.array(witness).transpose(1,0,2)
def forecast30(q,log):
    M=panel28(M30);O=panel28(O29);owner=O['owner'];W=panel28(S29)['answer34_W']
    Y=O['response'];x=Y[:,:,0];P=Y[:,:,1];r,_=samples29();H=[];ledger=[]
    for l in range(27,35):
        A=B17(fetch30(M['origin'],l,3)).astype(float)
        H.append(W@unit23(A).T)
        ledger.append(flags30(x,H[-1],owner,M['same'],M['gen']))
        log('hs'+str(l),l-26,9)
    H=np.stack(H);obs=np.stack(ledger)
    need(abs(P-H[-1]).max()<1.e-10,'y endpoint')
    summaries=[];cases=[];passes={}
    for g,pool in enumerate(['all','genusSame']):
        truth=obs[-1,g];ok=truth[:,2]>-1e7;v=(truth[:,2]>1e-7)
        need(int(v.sum())==[112,69][g]and ok.sum()==[164,138][g],'anchor')
        for a,l in enumerate(range(27,35)):
            t=obs[a,g];pred=t[:,2]>1.e-7;match=(t[:,:2]==truth[:,:2]).all(1)
            hit=pred&v;info=report29(r[:164],v)
            stats=dict(pool=pool,layer=l,n=int(ok.sum()),true=int(v.sum()),pred=int(pred.sum()),tp=int(hit.sum()),fp=int((pred&~v).sum()),
                fn=int((v&~pred).sum()),recall=float(hit.sum()/v.sum()),precision=float(hit.sum()/max(pred.sum(),1)),
                sameWitness=int((hit&match).sum()),sameRival=int((hit&(t[:,1]==truth[:,1])).sum()),
                mae=float(abs(t[ok,2]-truth[ok,2]).mean()),genera=info['genera'],families=info['families'])
            summaries.append(stats)
            if l<34:passes[pool+str(l)]=bool(min(stats['precision'],stats['recall'])>=.90 and info['genera']>=20 and info['families']>=10)
        for i in np.flatnonzero(ok):
            cases.append(dict(pool=pool,code=r[i]['code'],true=bool(v[i]),**{'h'+str(a+27):obs[a,g,i,2]for a in range(8)}))
    archive20(F30,y=H,witness=obs);log('end',9,9)
    return dict(gates=passes,limit='Presence of any off-target dominating any target form at the given layer. Re-enumeration at each layer. Same-genus reference subset for evaluation, not a deployable predictor. Earliest accurate layer cannot be inferred on these exposed records.'),cases,summaries
if __name__=='__main__':
    stage30(F30,forecast30,SPEC30['prediction'],[M30])
