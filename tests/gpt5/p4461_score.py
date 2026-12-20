"""Paired causal transfer at fixed token count. Lower error means nearer donor."""
from p4461_run import (np,D,src,read,need,f64,color,margin,rms,t,ARMS,LAYERS,PANELS,NINE,FRAME,cap)

def targets(raw,choices):
    parts=np.split(raw,np.cumsum([len(g) for g in choices])[:-1],axis=1)
    v=np.stack([x.max(1) for x in parts],1)
    return v-v.mean(1,keepdims=True)

def contrast(value,pairs,kind):
    x=value.reshape(80,2,2,-1)
    if kind=='P':return x[pairs[:,0]]-x[pairs[:,1]]
    return (x[:,:,0]-x[:,:,1])[pairs]

def estimate(actual,hybrid,counts):
    d=actual.reshape(len(actual),-1)
    h=hybrid.reshape(len(hybrid),-1)
    den=np.sum(d*d)
    need(den>0,'no natural effect')
    parts=np.stack([np.sum(w*w,1) for w in [d,h-d,h]],1)
    sampled=counts@parts
    sampled=sampled[sampled[:,0]>0]
    ci=np.quantile(np.sqrt(sampled[:,1:]/sampled[:,:1]),[.025,.975],axis=0)
    return dict(total=rms(d),error=rms(h-d)/rms(d),prefix_error=rms(h)/rms(d),
        share=float((h*d).sum()/den),lo=float(ci[0,0]),hi=float(ci[1,0]),worst=float(np.max(abs(h-d))))

def score(q,sel):
    need(q==read(D/'questions.json') and sel==read(D/'selection.json'),'source')
    pairs=np.array(sel['pairs'])
    rng=np.random.default_rng(4461)
    mult={n:rng.multinomial(n,[1/n]*n,2000) for n in [38,80]}
    choices=q['design']['choices']
    cases=[{k:row[k] for k in ('case_id','noun','role','order','form')} for row in q['cases']]
    names=np.sort(pairs.ravel())
    table=[]
    tokens=[]
    for code in ARMS:
        with np.load(D/(code+'_logits.npz')) as f:
            raw=f['raw'].astype(float)
            s=f['scores']
        with np.load(D/(code+'_35.npz')) as f:
            h={k:f[k] for k in ['up','gate','product']}
            need(np.array_equal(cap.to_bits(cap.as_float(h['up'])*cap.as_float(h['gate'])),h['product']),'product')
        need(np.all(s[:,13]>=raw.max(1)) and np.isfinite(s).all(),'scores')
        for j,part in enumerate(np.split(raw,np.cumsum([len(g) for g in choices])[:-1],axis=1)):
            need(max(abs(np.logaddexp.reduce(part,1)-s[:,j]))<1e-5,'raw')
        if code=='base':
            offset=0
            for panel in PANELS:
                name,path,n=panel
                sl=slice(offset,offset+n)
                ref=t.load_data(panel,'00')
                need(np.array_equal(raw[sl],ref['raw']) and np.array_equal(s[sl],ref['scores']),'base logits')
                with np.load(path/'natural_b34.npz') as f:
                    for k,v in h.items():need(np.array_equal(v[sl],f[k][0][:,NINE]),k)
                for i in range(35,41):
                    if i==35:
                        with np.load(D/'base_35.npz') as f:state=f['state'][sl]
                    else:
                        with np.load(path/f'states_{i//8*8:02d}.npz') as f:state=f['states'][i%8,:,-1]
                    need(np.array_equal(state,ref['states'][i-35]),'base final')
                offset+=n
        out=color(s,q)
        vals={'z':f64(h['product'][:,-1]),'M':margin(raw,q),'colors':targets(raw,choices),
              'up':f64(h['up'][:,-1]),'nine':f64(h['product'])}
        for j,row in enumerate(cases):
            k=out[j]
            row[code+'_answer']=q['design']['colors'][k] if k>=0 else 'tie' if s[j,13]==s[j,14] else 'noncolour'
            for tag in ['M','z','up']:row[code+'_'+tag]=float(vals[tag][j])
        if code=='base':
            base=vals
            b=s
            continue
        kind=code[0]
        donors=np.array(sel[kind])
        if kind=='N':
            same=donors==np.arange(len(donors))
            need(np.array_equal(b[same],s[same]),'self intervention')
        for key,ix in FRAME.items():
            group=ix.reshape(80,4)
            use=ix if kind=='P' else group[names].ravel()
            j=donors[use]
            strict=(b[use,13]>b[use,14])&(b[j,13]>b[j,14])&(b[j,11]!=b[use,11])
            n_changed=int(strict.sum())
            unique=(s[use,13]>s[use,14])&strict
            hits=int((unique&(s[use,11]==b[j,11])).sum())
            retained=int((unique&(s[use,11]==b[use,11])).sum())
            for metric,v in vals.items():
                d=base[metric][donors]-base[metric]
                y=v-base[metric]
                for tag in ['main','interaction']:
                    def wrap(vec):
                        if tag=='interaction':return contrast(vec[ix],pairs,kind)
                        x=vec[ix].reshape(80,4,-1)
                        return x if kind=='P' else x[pairs]
                    full=wrap(d)
                    pred=wrap(y)
                    val=estimate(full,pred,mult[len(full)])
                    table.append(dict(frame=key,kind=kind,layer=int(code[1:]),metric=metric,test=tag,blocks=len(full),
                        **val,passed=bool(len(full)>=25 and val['total']>=.25 and val['error']<=.5)))
            tokens.append(dict(frame=key,kind=kind,layer=int(code[1:]),n=len(use),strict_changed=n_changed,
                donor=hits,original=retained,unresolved_or_other=n_changed-hits-retained))
    src.write_csv(D/'tokens.csv',tokens)
    src.write_csv(D/'effects.csv',table)
    need(len(table)==500 and len(tokens)==50,'grid')
    summary=[]
    for layer in LAYERS:
        for kind in 'PN':
            for metric in ['z','M']:
                for test in ('main','interaction'):
                    records=[v for v in table if v['layer']==layer and v['frame']!='S' and v['kind']==kind
                        and v['metric']==metric and v['test']==test]
                    need(len(records)==4,'frame')
                    summary.append(dict(layer=layer,kind=kind,metric=metric,test=test,
                         passed=sum(v['passed'] for v in records),max_error=max(v['error'] for v in records)))
    def good(i):return all(v['passed']==4 for v in summary if v['layer']==i)
    return dict(primary_27=good(27),secondary_33=good(33),summary=summary),cases,table
