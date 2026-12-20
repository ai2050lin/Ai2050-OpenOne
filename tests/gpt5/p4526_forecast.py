"""Shared-color regression: predict the opposite-layout score vector using just one source question."""
import p4524_base
from p4526_trace import *
from p4523_forecast import reference23
TAGS26=['zero','chars','tokens','name12','direct','scalar','lastMean','through27','through34','through39','timeline','wrong']
def build26(m,u,z,sub,lens):
    tr,te=sub['development'],sub['held']
    C,nG=contrast23(m,tr)
    rotate=np.arange(len(z))
    for _,g in bygen17(m,tr):rotate[g]=np.roll(g,1)
    weights={};pred={};predictions={}
    cuts=CUT26
    for a,origin in enumerate(('science','alias')):
        text=[u[4*i+2*a]for i in range(len(z))]
        kernels={}
        for tag,method in [('chars',lambda r:grams24(r['noun'])),('tokens',seq24)]:
            X=[method(v) for v in text]
            kernels[tag]=binary24(X,[X[i]for i in tr])
        for o in (0,1):
            V=unit23(B17(np.load(D25/'hs12.npy',mmap_mode='r')[2*a+o::4,0]).astype(float))
            kernels['name12']=V@V[tr].T
            for change in (0,1):
                t=a^change
                label=origin+('_cross'if change else '_same')
                tag=label+'_'+str(o)
                Y=z[:,t,1-o];delta=C@Y[tr];rx=z[:,a,o]
                # Training uses genus contrasts. Each uncentered held prediction requires only the source row.
                def fit(X,wrong=False,penalty=.10):
                    F=X.reshape(len(X),-1)
                    xd=(C@F[tr]).reshape(-1,X.shape[-1])
                    response=(C@Y[rotate[tr]] if wrong else delta).reshape(-1)
                    G=xd.T@xd;scale=np.sqrt(np.maximum(np.diag(G),1.e-15))
                    B=xd/scale
                    v=np.linalg.solve(B.T@B+penalty*np.eye(len(scale)),B.T@response)/scale
                    return X@v,v
                def kernel(K):
                    gram=C@K[tr]@C.T
                    reg=np.trace(gram)/nG
                    need(reg>0,'kernel scale')
                    return K@C.T@np.linalg.solve(gram+reg*np.eye(len(tr)),delta)
                P={'zero':np.zeros_like(rx),'direct':rx}
                for name,K in kernels.items():P[name]=kernel(K)
                P['scalar'],weights[tag+'_scalar']=fit(rx[...,None],penalty=0.)
                x=lens[:,1,:,a,o]
                P['lastMean'],weights[tag+'_lastMean']=fit(x[33:40].mean(0)[...,None])
                name=lens[:,0,:,a,o]
                for cutoff in (27,34,39):
                    keep=[c for c in cuts if c<=cutoff]
                    changes=np.diff(x[keep],axis=0).transpose(1,2,0)
                    key='through'+str(cutoff)
                    P[key],weights[tag+'_'+key]=fit(changes)
                nx=np.diff(name[cuts],axis=0,prepend=np.zeros_like(name[:1])).transpose(1,2,0)
                both=np.concatenate([changes,nx],axis=2)
                for k in ('timeline','wrong'):
                    P[k],weights[tag+'_'+k]=fit(both,k=='wrong')
                for key,v in P.items():
                    # Absolute offset is identified only by an average of training residuals.
                    val=v[te]+(Y[tr]-v[tr]).mean(0)
                    predictions.setdefault(label,{}).setdefault(key,[]).append(val)
                pred[tag+'_target']=Y[te]
    for k,v in predictions.items():
        pred[k]=np.stack([np.stack(v[t],1)for t in TAGS26],-1)
    return pred,weights

def evaluate26(q,log):
    m,u,z,y,f,sub=data26(q)
    data=np.load(T26/'local/panel.npz')
    P,W=build26(m,u,z,sub,data['lens'])
    log('models',1,5)
    te=sub['held'];index={t:i for i,t in enumerate(te)}
    summary=[];rows=[];result={}
    t0=TAGS26.index('timeline')
    names=['science_same','alias_same','science_cross','alias_cross']
    for h,tag in enumerate(names):
        forecasts=P[tag]
        target=np.stack([P[tag+'_'+str(o)+'_target']for o in (0,1)],1)
        err=forecasts-target[...,None]
        for j,k in enumerate(te):
            r=m['a'][k]
            rows.append(dict(source=tag,taxon=r['taxon'],alias=r['alias'],color=r['color'],family=f[k],genus=r['genus'],
               disjoint=r['disjoint'],referenceHit=bool((forecasts[j,:,:,t0].argmax(1)==y[k]).all()),
               targetHit=bool((target[j].argmax(1)==y[k]).all()),predicted='|'.join(inv.HUES[t]for t in forecasts[j,:,:,t0].argmax(1)),
               actual='|'.join(inv.HUES[t]for t in target[j].argmax(1)),rmse=float(np.sqrt((err[j,:,:,t0]**2).mean()))))
        result[tag]={}
        for scope in ['held','heldDisjoint','clean','strong','common','syn']:
            sel=sub[scope];pairs=pairing21(m,sel)
            if not len(pairs):continue
            i,j=np.array([[index[u],index[v]]for u,v in pairs]).T
            loss=((err[i]-err[j])**2).mean((1,2))
            agg,counts=draws26(m,pairs)
            val=agg(loss);R=1-val/val[:,0,None]
            x=[index[j] for j in sel]
            absolute=(err[x]**2).mean((0,1,2));globalR=1-absolute/absolute[0]
            gate=counts['genera']>=20 and counts['families']>=10
            main=R[:,t0]
            for g,method in enumerate(TAGS26):
                row=dict(task=tag,scope=scope,method=method,**counts,globalR=float(globalR[g]))
                ci21(row,'R',R[:,g]);ci21(row,'primaryGain',main-R[:,g])
                summary.append(row)
                if method in ('scalar','chars','tokens','wrong'):
                    gate &= bool(row['primaryGain']>(0 if method=='wrong'else .05) and row['primaryGainLo']>0)
            if scope in ['held','clean']:
                pred=forecasts[x,:,:,t0].mean(1)
                orientation=reference23(m,sel,pred,4526)
                result[tag][scope]=dict(reference=orientation,passed=bool(gate and main[0]>.10 and np.quantile(main,.025)>0 and
                    orientation['genera']>=20 and orientation['families']>=10 and orientation['reference'][0]>.5 and orientation['permutationP']<.025))
        log(tag,h+2,5)
    archive20(F26,**P,**W,train=sub['development'],test=te)
    ok=all(result[tag][scope]['passed']for tag in names[2:]for scope in ['held','clean'])
    return dict(tasks=result,passed=ok,methods=TAGS26,cuts=CUT26,
        limits='R scores differences inside genera, globalR is single-species MSE gain vs training mean. Cases are 11-group argmax diagnostics. Name and answer lens used up to hs39 only; source scalar and direct are terminal controls. Held views already exposed, no new blind.'),rows,summary
if __name__=='__main__':
    stage26(F26,evaluate26,'Prespecified shared ridge normalized each hue-tied increment by discovery contrasts L2; lambda .10. Blocks 0..39 at capture cuts; include hs0 for name, constant answer hs0 omitted. Lexical and normalized name12 Gram ridge scale one mean genus contrast. Use opposite order in every task. Full source final score and its calibrated scalar control; rotation keeps all held targets fixed. Predict one uncentered species row with discovery offset. 4096 genus label shuffles on predicted direction. Reference labels used for scoring only.',[P26,T26],['p4526_trace.py','p4523_forecast.py'])
