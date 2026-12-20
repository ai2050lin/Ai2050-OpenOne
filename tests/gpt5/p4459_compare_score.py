from p4459_compare import (c,m,a,t,np,CPU,D,ARMS,NEW,PANELS,FRAME,load_data,f64,rms,margin,color,read,need,src)
from p4459_score import guarded,differential

def predict(q,sel,first):
    with np.load(CPU/'basis.npz') as b:coeff=b['coeff']
    x,y=m.base(q)
    z=np.concatenate([m.field(name,path)['product'] for name,path,_ in PANELS])
    final=f64(np.concatenate([load_data(p,'000')['states'][-1] for p in PANELS]))
    gain=1/np.sqrt(np.mean(final**2,1,keepdims=True)+1e-6)/read(CPU/'selection.json')['scale']
    data=dict(y=y,gain=gain)
    for g in ['withZ']+NEW:
        units=sel[g]
        delta=z[:,units]@coeff[units]
        data[g]=m.gaps(x+delta,q,y)
        data[g+'_case']=m.gaps(x+delta*gain,q,y)
    with np.load(CPU/'forecast.npz') as f:need(np.array_equal(data['withZ'],f['DwithZ_in']),'forecast anchor')
    if first:np.savez(D/'forecast.npz',**data)
    with np.load(D/'forecast.npz') as f:need(all(np.array_equal(v,f[k]) for k,v in data.items()),'forecasts')
    return data

def score(q,sel):
    need(q==read(D/'questions.json') and sel==read(D/'selection.json'),'materials')
    v=predict(q,sel,False)
    y=v['y']
    valid=m.valid_pairs(y)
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
            origin='111' if 9998 in c.mask(arm,sel)[1] else '000'
            ref=load_data(p,origin)
            need(all(np.array_equal(part[k],ref[k]) for k in ['up','gate','product']),'Z')
        logits=np.concatenate([f['raw'] for f in parts]).astype(float)
        s=np.concatenate([f['scores'] for f in parts])
        need(np.isfinite(logits).all() and np.isfinite(s).all() and np.all(s[:,13]>=logits.max(1)),'scores')
        for j,group in enumerate(q['design']['choices']):
            need(max(abs(np.logaddexp.reduce(logits[:,[ids.index(i) for i in group]],1)-s[:,j]))<1e-5,'raw')
        Y[arm]=color(s,q)
        M[arm]=margin(logits,q)
        scores[arm]=m.gaps(logits,q,y)
        for j,r in enumerate(tab):
            h=Y[arm][j]
            r[arm+'_M']=float(M[arm][j])
            r[arm+'_answer']=q['design']['colors'][h] if h>=0 else 'tie' if s[j,13]==s[j,14] else 'noncolour'
    need(np.array_equal(Y['000'],y),'base')
    rng=np.random.default_rng(4459)
    rows=[]
    results=[]
    frames={}
    for label,ix in FRAME.items():
        ii=ix[::2]//2
        good=ii[valid[ii]]
        x=scores['000'][good]
        z=scores['111'][good]
        n=rms(z-x)
        tnames,groups=np.unique(names[good*2],return_inverse=True)
        estimates={}
        vectors=[(z-x)**2]
        for key in ['withZ']+NEW:
            arm=key+'_in'
            u=scores[arm][good]
            w=scores[key+'_out'][good]
            diff=M[arm]-M['000']
            selected,worst=guarded(diff,ix,a.frozen.read_pairs())
            data=dict(frame=label,arm=key,n=len(good),names=len(tnames),rms=n,
                rescue=rms(w-x)/n,only=rms(u-z)/n,forecast=rms(v[key][good]-u)/rms(u-x),
                native=rms(v[key+'_case'][good]-u)/rms(u-x),guarded=selected,worst=worst,
                white_pair_shift=rms(differential(diff,ix)),changed=int(((y[ix]>=0)&(Y[arm][ix]!=y[ix])).sum()))
            data['both']=max(data['rescue'],data['only'])<=.5
            estimates[key]=data
            results.append(data)
            if key in ['withZ','sizeZ']:vectors.extend([(w-x)**2,(u-z)**2])
        base=estimates['withZ']
        alt=estimates['sizeZ']
        counts=np.zeros((len(tnames),5))
        np.add.at(counts,groups,np.stack(vectors,1))
        boot=rng.multinomial(len(tnames),[1/len(tnames)]*len(tnames),2000)@counts
        e=np.sqrt(boot[:,1:]/boot[:,:1])
        ci=np.quantile(e[:,:2]-e[:,2:4],[.025,.975],axis=0).T.tolist()
        frames[label]=dict(methods=estimates,difference_ci=ci,
            preferred=all(base[k]<=.9*alt[k] for k in ['rescue','only']))
        for j in good:
            rows.append(dict(frame=label,noun=names[2*j],first=tab[2*j]['case_id'],second=tab[2*j+1]['case_id'],
                index=int(j),**{k:scores[k][j] for k in ARMS}))
    src.write_csv(D/'arms.csv',results)
    need(len(rows)==252,'pair count')
    return dict(frames=frames,preferred=all(frames[k]['preferred'] for k in ['old0','old1','A','B'])),tab,rows
