"""Frozen scoring for directional first-step control and its side effects."""
import csv
from p4464_input import (r,ARMS,D,source,np,read,HUES,color,need,rotations,f64)
from p4462_run import maxima,gap

def score(q,sel):
    ix=np.array(sel['active'])
    rows=[q['cases'][i] for i in ix]
    n=len(rows)
    stable={v['symbol'] for v in csv.DictReader((r.D/'pairs.csv').open(encoding='utf-8-sig')) if v['both']=='True'}
    both=np.array([x['symbol'] in stable for x in rows])
    reference=np.array([x['gold'] for x in rows])
    names=np.array([x['symbol'] for x in rows])
    family=np.array([x['family'] for x in rows])
    order=np.array([x['order'] for x in rows])
    field=np.array([x['field'] for x in rows])
    stage=np.array([x['stage'] for x in rows])
    def label(y):return HUES[y] if y>=0 else 'other'
    table=[dict(**{k:x[k] for k in ['case_id','stage','family','symbol','noun','field','order','form','hint']},
                ref=HUES[x['gold']],token=int(x['ids'][pos]),stable=bool(b))
              for x,pos,b in zip(rows,sel['indices'],both,strict=True)]
    data={}
    with np.load(D/'updates.npz') as f:updates={k:f64(v) for k,v in f.items()}
    with np.load(D/'dose.npz') as f:dose=dict(f)
    x=updates['original']
    need(np.array_equal(x,rotations(q,sel)[0]),'x')
    summary=dict(identity=read(D/'identity.json'),tokens=len(x),max_norm_error={},dose={},gates={})
    norm=lambda v:np.linalg.norm(v,axis=1)
    for key in ['base']+ARMS:
        if key=='base':
            raw=source('base','raw')[ix];s=source('base','scores')[ix]
            z=f64(source('B34','product')[ix,9998])
            step=np.zeros(n)
        else:
            with np.load(D/(key+'.npz')) as f:raw=f['raw'];s=f['scores']
            z=f64(np.load(D/(key+'_z.npy')))
            if key.startswith('early'):step=dose[key].astype(float)
            else:
                u=updates[key]
                summary['max_norm_error'][key]=float(np.max(np.abs(norm(u)/norm(x)-1)))
                step=np.repeat(norm(u-x),8)
            ratio=step/np.repeat(norm(x),8)
            summary['dose'][key]=np.quantile(ratio,[0,.5,1]).tolist()
        y=maxima(raw.astype(float),q)[0]
        m=y[:,9]-y[:,2]
        w=gap(y)
        top=color(s,q)
        need(np.isfinite(np.column_stack([s,raw,z])).all() and len(m)==n,'finite')
        data[key]=(m,w,z,top)
        for j,v in enumerate(table):
            for col,value in dict(m=float(m[j]),w=float(w[j]),z=float(z[j]),first=label(top[j]),top=int(s[j,11]),
                         dose=float(step[j]),tie=bool(s[j,13]==s[j,14])).items():v[key+'_'+col]=value
    base,bw,bz,bt=data['base']
    d=(data['plus'][0]-data['minus'][0])/2
    after=(data['earlyPlus'][0]-data['earlyMinus'][0])/2
    rng=data['random'][0]-base
    wrong=data['wrong'][0]-base
    groups=[]
    main=stage=='main'
    for st,sel_stage in [('main',main),('pilot',~main),('all',np.ones(n,bool)),('stable_main',main&both)]:
        for o in ['NP','PN','all']:
            choose=sel_stage if o=='all' else sel_stage&(order==o)
            if not choose.any():continue
            if o!='all' and st=='main':
                fam,inv=np.unique(family[choose],return_inverse=True)
                nf=len(fam)
                count=len(set(names[choose]))
                draws=np.random.default_rng(4464).multinomial(nf,np.full(nf,1/nf),size=2000)
                A=np.column_stack([np.bincount(inv,weights=h[choose]) for h in [d,rng,wrong]])
                means=(draws@A)/(draws@np.bincount(inv))[:,None]
                net=float(d[choose].mean()-max(abs(rng[choose].mean()),abs(wrong[choose].mean())))
                lo,hi=np.quantile(means[:,0]-np.abs(means[:,1:]).max(1),[.025,.975]).tolist()
                median=float(np.median(d[choose]))
                passed=bool(nf>=20 and count>=64 and net>=.25 and lo>0 and median>0 and read(r.D/'main_gate.json')['passed'])
                summary['gates'][o]=dict(species=count,families=nf,effect=float(d[choose].mean()),random=float(rng[choose].mean()),
                          wrong=float(wrong[choose].mean()),median=median,net=net,lo=lo,hi=hi,early=float(after[choose].mean()),passed=passed)
            for part in ['flower','fruitseed','all']:
                mask=choose if part=='all' else choose&(field==part)
                need(mask.any(),'part')
                for key,(m,w,z,top) in data.items():
                    avg=lambda a:float(a[mask].mean())
                    num=lambda a:int(a[mask].sum())
                    groups.append(dict(stage=st,order=o,part=part,arm=key,n=num(mask),delta=avg(m-base),effect=avg(d),
                        early=avg(after),delta_white=avg(w-bw),delta_unit=avg(z-bz),mean_abs_unit=avg(abs(z-bz)),
                        correct=num(top==reference),white=num(top==9),brown=num(top==2),other=num(top<0),
                        same_hue=num((top==bt)&(bt>=0)),lost=num((bt==reference)&(top!=reference)),
                        gained=num((bt!=reference)&(top==reference)),switch=num((top!=bt)&(bt>=0)&(top>=0))))
    summary['passed']=bool(len(summary['gates'])==2 and all(y['passed'] for y in summary['gates'].values()))
    summary['paired']={}
    for arm in ['plus','minus','random','wrong','earlyPlus','earlyMinus']:
        top=data[arm][3]
        def paired(v):return v[main].reshape(-1,4,2)
        flips=paired((bt!=top)&(bt>=0)&(top>=0))
        hit=paired((bt==reference)&(top!=reference))
        summary['paired'][arm]=dict(both_hue_switches=int(flips.all(2).sum()),both_losses=int(hit.all(2).sum()),
               one_loss=int((hit.sum(2)==1).sum()),both_white=int(paired(top==9).all(2).sum()),
               stable_losses=int(((bt==reference)&(top!=reference)&main&both).sum()),
               stable_prompts=int((main&both).sum()))
    return summary,table,groups
