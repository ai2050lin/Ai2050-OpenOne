"""Frozen discovery rule, per-name estimates, and intervention checks for P4455."""
from p4455_panel import np,need,cap,read,ARMS,D
from p4454_metrics import hue
from p4455_source import rms,contrasts,share,rank,ledger

def f64(bits):
    return cap.as_float(bits).astype(float)

def groups(y):
    return y.reshape((-1,4,2,*y.shape[1:]))

def color(a,q):
    return hue(a,q['design']['choices'])

def margin(raw,q):
    ids=q['design']['choices']
    white=set(ids[q['design']['colors'].index('white')])
    w=np.array([x in white for group in ids for x in group])
    return raw[:,w].max(1)-raw[:,~w].max(1)

def selection(q,v33,v34,a33,n33,n34,base):
    h=color(base,q)
    rates=(groups(h)>=0).reshape(-1,2,4).mean((0,2))
    need(len(h)==192 and rates.min()>=.5 and rates.mean()>=.65,'discovery behaviour gate: '+str(rates))
    X=f64(v33['product'][0])
    Y=f64(v34['product'][0])
    u=f64(v34['up'][0,:,9998])
    mag=(np.mean(X**2,axis=0)**.5)*n33
    other=(np.mean(Y**2,axis=0)**.5)*n34
    coeff=share(contrasts(groups(X)),contrasts(groups(u)))*a33
    t=int(np.argmax(coeff))
    need(coeff[t]>0 and mag[t]>0 and other[9998]>0,'no supported candidate')
    matched=sorted([i for i in range(len(mag)) if i!=t and mag[i]>0],
                   key=lambda i:(abs(np.log(mag[i]/mag[t])),i))[:4]
    return dict(target=t,matched=matched,relative=(mag[matched]/mag[t]).tolist(),
        legacy_ratio=(other[[7339,15287]]/other[9998]).tolist(),share=float(coeff[t]),
        controls_share=coeff[matched].tolist(),u_mean=groups(u).mean(0).tolist(),rates=rates.tolist(),
        top=np.argsort(-coeff,kind='stable')[:12].tolist())

def load(folder,names):
    with np.load(folder,allow_pickle=False) as f:
        return {k:f[k] for k in names}

def paired_share(u,alter,f):
    sl=slice(2*f,2*f+2)
    y=contrasts(groups(u)[:,sl])
    x=contrasts(groups(u-alter)[:,sl])
    need(np.sum(y*y)>0,'paired variance')
    return float((x*y).sum()/(y*y).sum())

def per_role(rows,q,h,top,role,boost,fit):
    base=h['base']
    white=q['design']['colors'].index('white')
    report={}
    for frame in [-1,0,1]:
        orig=np.array([r['role']==role and (frame<0 or frame==r['form']) for r in rows])
        groupset={}
        losses=[]
        for lab in ['white','other']:
            mask=orig&(base>=0)&((base==white) if lab=='white' else (base!=white))
            ct=mask.reshape(-1,8).sum(1)
            n=int(ct.sum())
            count=int((ct>0).sum())
            arms={}
            for k,v in h.items():
                loss=mask&(v!=base)
                per=loss.reshape(-1,8).sum(1)/np.maximum(ct,1)
                mu=float(per[ct>0].mean()) if count else None
                arms[k]=dict(lost=int(loss.sum()),flip=int((loss&(v>=0)).sum()),
                    tie=int((loss&(top[k]<0)).sum()),other_token=int((loss&(v<0)&(top[k]>=0)).sum()),
                    fraction=mu,changed_names=int((per>0).sum()))
                if k=='off':
                    denom=boost@(ct>0)
                    losses.append(np.divide(boost@per,denom,out=np.full(len(denom),np.nan),where=denom>0))
            groupset[lab]=dict(rows=n,names=count,arms=arms)
        est=[groupset[k]['arms']['off']['fraction'] for k in ('white','other')]
        interval=losses[0]-losses[1]
        good=interval[np.isfinite(interval)]
        report[str(frame)]=dict(groupset,difference=est[0]-est[1] if None not in est else None,
              interval=np.quantile(good,[.025,.975]).tolist() if len(good) else None,valid_bootstrap=len(good))
    allr=report['-1']
    a=allr['white']['arms']
    status=dict(power=min(allr[k]['names'] for k in ['white','other'])>=12,
        size=allr['difference'] is not None and allr['difference']>=.20,
        lower=allr['interval'] is not None and allr['interval'][0]>0,
        frames=all(report[k]['difference'] is not None and report[k]['difference']>0 for k in ['0','1']),
        controls=bool(allr['white']['names'] and all(a['off']['fraction']>=a[k]['fraction']+.1 for k in ('off7339','off15287'))),
        calibrated=fit)
    return dict(details=report,status=status,passed=all(status.values()))

def score(q,folder):
    sel=read(folder/'selection.json')
    meta=load(folder/'weights.npz',['w','gamma','a33','n33','n34','scale'])
    fields={}
    for split in ['discovery','evaluation']:
        path=folder/split
        a,b=[load(path/f'natural_b{i}.npz',('gate','up','product','post','input','write','output')) for i in (33,34)]
        cap.verify(a)
        cap.verify(b)
        x=f64(b['input'][0])
        u=f64(b['up'][0,:,9998])
        g=f64(b['gate'][0,:,9998])
        z=f64(b['product'][0,:,9998])
        inv,check,dot=ledger(x,f64(b['post'][0]),u,meta['w'],meta['gamma'])
        X=f64(a['product'][0])
        if split=='discovery':
            orig=load(path/'base.npz',['scores'])['scores']
            need(selection(q,a,b,meta['a33'],meta['n33'],meta['n34'],orig)==sel,'selection drift')
        else:
            need(len(u)==640,'test rows')
        h={}
        m={}
        y={}
        top={}
        data={}
        for arm in ARMS:
            trial=load(path/(arm+'.npz'),['scores','raw','up','gate','product','states'])
            v=trial['scores']
            need(v.shape==(len(u),16) and trial['raw'].shape==(len(u),48) and
                 np.isfinite(v).all() and np.isfinite(trial['raw']).all(),'logit output')
            if arm=='base':ref=trial
            if arm=='sham':need(all(np.array_equal(ref[k],trial[k]) for k in ref),'sham')
            h[arm]=color(v,q)
            m[arm]=margin(trial['raw'].astype(float),q)
            y[arm]=f64(trial['up'])
            top[arm]=np.where(v[:,13]>v[:,14],v[:,11],-1).astype(int)
            data[arm]=dict(hue=h[arm],M=m[arm],u=y[arm],top=top[arm])
            if arm=='base':
                need(np.array_equal(u,y[arm]) and np.array_equal(z,f64(trial['product'])) and
                    np.array_equal(g,f64(trial['gate'])),'B34 passive')
            if arm=='off':need(not trial['product'].any(),'off failed')
            if arm in ('swap_u','swap_both'):need(np.array_equal(y[arm],u[np.arange(len(u))^1]),'paired value')
            if arm=='b33_rescue_u':need(np.array_equal(y[arm],u),'restore up')
            if arm=='b33_only_u':need(np.array_equal(y[arm],y['b33_off']),'isolate up')
        parts=meta['scale']*(meta['w']*meta['gamma'])
        with np.load(path/'states_32.npz',allow_pickle=False) as st:
            h33=f64(st['states'][1,:,-1])
            need(np.array_equal(st['states'][2,:,-1],a['output'][0]),'B33 output')
        values=dict(before33=h33@parts,attention33=(f64(a['post'][0])-h33)@parts,
           mlp33=(f64(a['output'][0])-f64(a['post'][0]))@parts,
           attention34=(f64(b['post'][0])-f64(a['output'][0]))@parts)
        values['norm_and_round']=u-sum(values.values())
        values['write33']=X@meta['a33']
        values['top33']=X[:,sel['target']]*meta['a33'][sel['target']]
        values['write33_round']=values['mlp33']-values['write33']
        fields[split]=(u,z,h,m,y,top,data,values,check)
    a=fields['discovery']
    u,z,h,m,y,top,data,values,check=fields['evaluation']
    rows=q['cases'][192:]
    bh=h['base']
    rate=(groups(bh)>=0).reshape(-1,2,4).mean((0,2))
    fit=bool(min(rate)>=.5 and all(.8<=r<=1.25 for r in sel['legacy_ratio']))
    boost=np.random.default_rng(4455).multinomial(80,[1/80]*80,size=4000)
    via={str(r):per_role(rows,q,h,top,r,boost,fit) for r in range(2)}
    result=dict(selection=sel,discovery_dot=a[-1],evaluation_dot=check,frame_hue=rate.tolist(),
        strict=via,behaviour_only=True,cue='M is max white minus best nonwhite colour token, never a truth label')
    delta=a[3]['off']-a[3]['base']
    t=m['off']-m['base']
    coef=np.linalg.lstsq(np.column_stack([np.ones(len(delta)),-a[1]]),delta,rcond=None)[0]
    pred=dict(constant=np.full_like(t,delta.mean()),role=np.tile(delta.reshape(-1,8).mean(0),80),
              product=coef[0]-coef[1]*z)
    result['linear']=coef.tolist()
    result['by_frame']={}
    for f in [-1,0,1]:
        subset=np.array([f==-1 or r['form']==f for r in rows])
        y0=m['base'][subset]
        shift=m['b33_off'][subset]-y0
        error=m['b33_only_u'][subset]-m['b33_off'][subset]
        rescue=m['b33_rescue_u'][subset]-y0
        e=dict(rms_shift=rms(shift),rms_rescue=rms(rescue),rms_only_error=rms(error),
           rmse={k:rms((p-t)[subset]) for k,p in pred.items()},zero_rmse=rms(t[subset]),
           u_only_match=rms(shift)>=.25 and max(rms(error),rms(rescue))<=.7*rms(shift),
           rmsgap={k:rms((m[k]-m['base'])[subset]) for k in ARMS},
           swap_distance={k:rms((m[k]-m['swap_both'])[subset]) for k in ['base','swap_u','swap_g']},
           losses={k:int(((bh>=0)&(bh!=v)&subset).sum()) for k,v in h.items()})
        if f>=0:
            shares={k:paired_share(u,y[k],f) for k in ['b33_off','match0','match1','match2','match3']}
            e['shares']=shares
            e['sources']={k:paired_share(u,u-v,f) for k,v in values.items()}
            e['via']=shares['b33_off']>=.1 and shares['b33_off']>max(abs(shares[f'match{i}']) for i in range(4))+.02
        result['by_frame'][str(f)]=e
    result['path_pass']=bool(min(rate)>=.5 and all(.8<=r<=1.25 for r in sel['relative']) and
        all(result['by_frame'][str(i)]['via'] and result['by_frame'][str(i)]['u_only_match'] for i in [0,1]))
    cases=[]
    for i,r in enumerate(rows):
        entry={k:r[k] for k in ('case_id','noun','item','form','role','order','phrase')}
        entry.update(z=z[i],**{k:v[i] for k,v in values.items()},**{'pred_'+k:v[i] for k,v in pred.items()})
        for arm,fields in data.items():
            j=fields['hue'][i]
            entry.update({arm+'_answer':q['design']['colors'][j] if j>=0 else ('tie' if fields['top'][i]<0 else 'noncolour'),
                arm+'_M':float(fields['M'][i]),arm+'_up':float(fields['u'][i]),arm+'_token':int(fields['top'][i])})
        cases.append(entry)
    return result,cases
