"""Score an archived or a newly tested arm. Only this module accesses response labels."""
from p4460_run import (np,D,t,a,m,g,rms,margin,f64,cap,need,PANELS,FRAME,NINE,differential)

def measure(q,raw,y,ix,actual,v,z,p):
    idx=ix[::2]//2
    j=idx[m.valid_pairs(y)[idx]]
    before=m.gaps(raw,q,y)[j]
    d=m.gaps(actual,q,y)[j]-before
    dp=m.gaps(v,q,y)[j]-before
    w=margin(actual,q)-margin(raw,q)
    wp=margin(v,q)-margin(raw,q)
    a1=differential(w,ix)
    b1=differential(wp,ix)
    pairs=a.frozen.read_pairs()
    stable=(y[ix].reshape(80,2,2).transpose(0,2,1).reshape(160,2)==q['design']['colors'].index('white')).all(1)[pairs].all(1)
    return dict(n=len(j),each=[int((j%2==o).sum()) for o in [0,1]],stable=int(stable.sum()),
        z_error=rms(z[ix]-p[ix]),z_total=rms(z[ix]),D_error=rms(dp-d),D_total=rms(d),M_error=rms((wp-w)[ix]),
        M_total=rms(w[ix]),paired_error=rms(a1-b1),paired_total=rms(a1),stable_error=rms((a1-b1)[stable]),
        stable_total=rms(a1[stable]),max_M_error=float(max(abs((wp-w)[ix]))),max_M=float(max(abs(w[ix]))),
        max_pred=float(max(abs(wp[ix]))),same_direction=int(((d*dp)>0).sum()))

def zraw(base,data,w,z):
    return base+(z@w['coeff'])*data['scale'][:,None]

def observed():
    out=[]
    for name,_,n in PANELS:
        with np.load(t.D/(name+'_swap_b34.npz')) as f:
            out.append({k:f64(f[k][0] if k=='post' else f[k][0][:,NINE]) for k in ['up','gate','product','post']})
    return {key:np.concatenate([v[key] for v in out]) for key in out[0]}

def original(q,data,w):
    raw,y=m.base(q)
    obs=observed()
    target=np.concatenate([g.load_data(p,'shared_in')['raw'] for p in PANELS]).astype(float)
    true=obs['product']-data['product']
    pred={key[3:]:v for key,v in data.items() if key.startswith('dz_')}
    pred['oracle']=true
    by={k:zraw(raw,data,w,z) for k,z in pred.items()}
    cols={}
    for key in ['up','gate']:
        cols[key]=rms(data[key]-data['base_'+key[0]])/rms(data[key])
    need(max(cols.values())<.025,'row baseline')
    stats={}
    cases=[]
    byunit=[]
    M=margin(raw,q)
    actual=margin(target,q)-M
    predicted={k:margin(v,q)-M for k,v in by.items()}
    for f,ix in FRAME.items():
        tests={k:measure(q,raw,y,ix,target,by[k],true,z) for k,z in pred.items()}
        main=tests['full']
        criteria=dict(coverage=min(main['each'])>=10,z=main['z_error']<=.2*main['z_total'],
            gap=main['D_error']<=.5*main['D_total'],paired=main['paired_error']<=.75*main['paired_total'],
            benchmarks=main['D_error']<=.9*min(tests[b]['D_error'] for b in ['mean','other']))
        delta=(obs['post']-data['r'])[ix]
        stats[f]=dict(tests=tests,criteria=criteria,passed=all(criteria.values()),
            residual_relative=rms(delta-data['predicted_write'][ix])/rms(delta))
        for col,u in enumerate(NINE):
            row=dict(frame=f,unit=u)
            for tag,old,guess,new in [('up',data['up'],data['after_u'],obs['up']),
                   ('gate',data['gate'],data['after_g'],obs['gate']),('product',data['product'],
                    data['product']+pred['full'],obs['product'])]:
                row[tag+'_rms']=rms((new-old)[ix,col])
                row[tag+'_error']=rms((new-guess)[ix,col])
            byunit.append(row)
        for i in ix:
            r=q['cases'][i]
            cases.append(dict(case_id=r['case_id'],frame=f,noun=r['noun'],role=r['role'],order=r['order'],
              observed=actual[i],**{k:v[i] for k,v in predicted.items()}))
    return dict(frames=stats,baseline=cols,passed=all(stats[k]['passed'] for k in ['old0','old1','A','B'])),cases,byunit
