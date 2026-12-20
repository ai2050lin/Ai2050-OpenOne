"""Read out causal paths and compare with the sealed CPU forecast."""
from itertools import permutations
from p4459_cube import (m,a,np,CPU,D,ARMS,BITS,PANELS,TARGET,FRAME,GROUPS,mask,load_data,src,read,need,margin,rms,color)
from p4459_predict import differential

def shap(v):
    attrib={f:np.zeros_like(v['000'],dtype=float) for f in 'ROZ'}
    for perm in permutations(range(3)):
        k='000'
        for i in perm:
            nk=k[:i]+'1'+k[i+1:]
            attrib['ROZ'[i]]+=(v[nk]-v[k])/6
            k=nk
    need(np.allclose(sum(attrib.values()),v['111']-v['000'],atol=1e-9),'closure')
    return attrib

def project(total,v,names,rng):
    labs,ix=np.unique(names,return_inverse=True)
    n=len(labs)
    pool=np.zeros((n,4))
    np.add.at(pool,ix,np.stack([total*total]+[v[p]*total for p in 'ROZ'],1))
    estimate=pool.sum(0)
    boot=rng.multinomial(n,[1/n]*n,2000)@pool
    boot=boot[boot[:,0]>0]
    ci=np.quantile(boot[:,1:]/boot[:,:1],[.025,.975],axis=0)
    r={p:float(estimate[j+1]/estimate[0]) for j,p in enumerate('ROZ')}
    need(abs(sum(r.values())-1)<1e-7,'projection sum')
    return dict(n=len(total),names=n,rms=rms(total),**r,ci=ci.T.tolist())

def guarded(v,ix,pairs):
    dv=abs(v[ix].reshape(80,2,2).transpose(0,2,1).reshape(160,2))
    smallest=dv.min(1)
    largest=dv.max(1)
    other=np.where(np.eye(160,dtype=bool),0.,largest).max(1)
    flags=(smallest>0)&(other<=.1*smallest)
    return int(flags[pairs].all(1).sum()),float(largest.max())

def score(q,sel):
    need(q==read(D/'questions.json') and sel==read(D/'selection.json'),'materials')
    rng=np.random.default_rng(4459)
    with np.load(CPU/'forecast.npz') as raw:
        forecast={k:raw[k] for k in raw.files if not k.startswith('raw')}
    y=forecast['y']
    valid=m.valid_pairs(y)
    hues=q['design']['colors']
    white=hues.index('white')
    yes=(y[::2]==white)|(y[1::2]==white)
    names=np.array([r['noun'] for r in q['cases']])
    tab=[{k:r[k] for k in ('case_id','noun','order','role','form')} for r in q['cases']]
    scores={}
    M={}
    Y={}
    ids=sum(q['design']['choices'],[])
    for arm in ARMS:
        parts=[load_data(p,arm) for p in PANELS]
        for part,p in zip(parts,PANELS):
            need(part['states'].shape==(6,p[-1],5120),'state')
            origin='111' if TARGET in mask(arm,sel)[1] else '000'
            ref=load_data(p,origin)
            need(all(np.array_equal(part[k],ref[k]) for k in ['up','gate','product']),'Z')
        v=np.concatenate([f['raw'] for f in parts]).astype(float)
        s=np.concatenate([f['scores'] for f in parts])
        need(np.isfinite(v).all() and np.isfinite(s).all() and np.all(s[:,13]>=v.max(1)),'scores')
        for j,group in enumerate(q['design']['choices']):
            need(max(abs(np.logaddexp.reduce(v[:,[ids.index(i) for i in group]],1)-s[:,j]))<1e-5,'logit')
        Y[arm]=color(s,q)
        M[arm]=margin(v,q)
        scores[arm]=m.gaps(v,q,y)
        for j,t in enumerate(tab):
            h=Y[arm][j]
            t[arm+'_M']=float(M[arm][j])
            t[arm+'_answer']=hues[h] if h>=0 else 'tie' if s[j,13]==s[j,14] else 'noncolour'
    need(np.array_equal(Y['000'],y) and np.array_equal(scores['000'],forecast['D000']),'reference')
    paths=shap(scores)
    wm=shap(M)
    oldpairs=a.frozen.read_pairs()
    frames={}
    rows=[]
    totals=[]
    for label,ix in FRAME.items():
        ii=ix[::2]//2
        good=ii[valid[ii]]
        base=scores['000'][good]
        full=scores['111'][good]-base
        n=rms(full)
        sub={}
        for name,subset in [('D',good),('white',good[yes[good]]),('nonwhite',good[~yes[good]])]:
            sub[name]=project(scores['111'][subset]-scores['000'][subset],
                {p:w[subset] for p,w in paths.items()},names[subset*2],rng)
        sub['M']=project(M['111'][ix]-M['000'][ix],{p:w[ix] for p,w in wm.items()},names[ix],rng)
        for j in good:
            row=dict(frame=label,noun=names[2*j],first=tab[2*j]['case_id'],second=tab[2*j+1]['case_id'],
                order=tab[2*j]['order'],outer=hues[y[2*j]],inner=hues[y[2*j+1]],index=int(j))
            row.update({p:w[j] for p,w in paths.items()})
            row.update({k:scores[k][j] for k in ARMS})
            rows.append(row)
        methods={}
        for name,k,other in [('R','100','011'),('O','010','101'),('Z','001','110'),('OZ','011','100')]+[
                      (g,g+'_in',g+'_out') for g in GROUPS]:
            delta=scores[k][good]-base
            rest=scores[other][good]-base
            pred=forecast['D'+k][good]-base
            alt=min(rms(forecast['D'+key][good]-base-delta) for key in ('000','uniform','001'))
            diff=M[k]-M['000']
            dp=forecast['M'+k]-M['000']
            gcount,worst=guarded(diff,ix,oldpairs)
            changed=(y[ix]>=0)&(Y[k][ix]!=y[ix])
            donor=(Y[k][ix]==y[ix^1])&np.repeat(valid[ii],2)
            data=dict(total=n,own=rms(delta),rescue=rms(rest)/n,only=rms(full-delta)/n,
               forecast=rms(pred-delta),ref=alt,restore_forecast=rms(forecast['D'+other][good]-base-rest),
               signed=float(full@delta/(full@full)),M_error=rms((dp-diff)[ix]),M_zero=rms(diff[ix]),
               white_pair_error=rms(differential(dp-diff,ix)),white_pair_zero=rms(differential(diff,ix)),
               worst=worst,pred_worst=float(max(abs(dp[ix]))),guarded=gcount,changed=int(changed.sum()),
               strict=int((y[ix]>=0).sum()),donor=int(donor.sum()),both=int(donor.reshape(-1,2).all(1).sum()),
               same_hue_changed=int((changed&(y[ix]==y[ix^1])).sum()))
            methods[name]=data
            totals.append(dict(frame=label,method=name,**data))
        x=methods['withZ']
        sub['methods']=methods
        sub['relativeO']=rms(scores['sixteen_in'][good]-scores['010'][good])/methods['O']['own']
        sub['passed']=bool(min(sum((good%2)==j) for j in [0,1])>=10 and n>=.25 and
            max(x['rescue'],x['only'])<=.5 and x['forecast']<=min(.5*x['own'],.9*x['ref']))
        frames[label]=sub
    src.write_csv(D/'arms.csv',totals)
    need(len(rows)==252,'frozen pairs')
    return dict(frames=frames,passed=all(v['passed'] for k,v in frames.items() if k!='S')),tab,rows
