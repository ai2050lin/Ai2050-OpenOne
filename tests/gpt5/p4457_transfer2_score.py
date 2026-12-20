"""All detector parameters determined from old B33/34 activations only, before pilot."""
from p4457_transfer2 import (np,addr,b,bird,D,prev,read,need,gate,margin,color,f64,host,src,cap,rms,save)
from p4457_address import REG,best_unit

def product(folder,j):
    with np.load(folder/f'natural_b{j}.npz') as f:return f64(f['product'][0])

def identity():
    return np.repeat(np.arange(80),8)*2+np.arange(640)%2

def train():
    t=identity()
    params={}
    for j in [33,34]:
        X=product(prev.D/'evaluation',j)
        for f in [0,1]:
            ix=np.flatnonzero(np.arange(640)//4%2==f)
            y=(t[ix,None]==np.arange(160)).astype(float)
            def fit(x,squared=False):
                gram=x[ix]@x[ix].T
                if squared:gram=gram**2
                gram.flat[::len(ix)+1]+=REG*gram.diagonal().mean()
                return np.linalg.solve(gram,y)
            params[f'b{j}_product_{f}']=fit(X)
            if j==33:
                params[f'kernel33_{f}']=fit(X,True)
                _,units=best_unit(X,ix,y)
                vals=X[np.ix_(ix,units)]
                counts=np.where(y!=0,np.abs(vals),np.inf).min(0)
                need((counts>0).all(),'single norm')
                params[f'unit_{f}']=np.array(units)
                params[f'scale_{f}']=np.sign((vals*y).sum(0))/counts
            else:params[f'unit9998_{f}']=fit(X[:,9998:9999])
    return params

def detectors(params,existing=False):
    dirs=[prev.D/'evaluation',D/'test',prev.D/'discovery',D/'pilot',bird.D/'test']
    results={}
    for j in [33,34]:
        X=product(dirs[0],j)
        Y=X if existing else np.concatenate([X]+[product(d,j) for d in dirs[1:]])
        for f in [0,1]:
            ix=np.flatnonzero(np.arange(640)//4%2==f)
            kernel=Y@X[ix].T
            k=f'b{j}_product_{f}'
            results[k]=kernel@params[k]
            if j==33:
                results[f'square33_{f}']=results[k]**2
                results[f'single33_{f}']=Y[:,params[f'unit_{f}']]*params[f'scale_{f}']
                k=f'kernel33_{f}'
                results[k]=(kernel**2)@params[k]
            else:
                k=f'unit9998_{f}'
                results[k]=(Y[:,9998:9999]@X[ix,9998:9999].T)@params[k]
    with np.load(addr.D/'outputs.npz') as data:
        for k,v in results.items():need(np.allclose(v[:640],data[k],atol=1e-7,rtol=1e-7),'detector drift '+k)
    return results

def freeze_detector():
    params=train()
    detectors(params,True)
    np.savez(D/'detector.npz',**params)

def batch(q,path):
    need(read(path/'questions.json')==q,'questions')
    with np.load(path/'base.npz') as a,np.load(path/'off.npz') as o,np.load(path/'sham.npz') as s:
        rates=gate(q,a)
        need(read(path/'gate.json')['rates']==rates and all(np.array_equal(a[k],s[k]) for k in a.files),'sham')
        need(not o['product'].any() and np.array_equal(a['up'],o['up']) and np.array_equal(a['gate'],o['gate']),'knockout')
        need(np.array_equal(cap.to_bits(cap.as_float(a['up'])*cap.as_float(a['gate'])),a['product']),'product')
        for j in [31,32,33,34]:
            with np.load(path/f'natural_b{j}.npz') as data:cap.verify({k:data[k] for k in data.files})
        scores=q['design']['choices']
        ids=sum(scores,[])
        cols=q['design']['colors']
        white=cols.index('white')
        for arm in (a,o):
            v=arm['raw'].astype(float)
            t=arm['scores']
            for j,tok in enumerate(scores):
                need(np.max(abs(np.logaddexp.reduce(v[:,[ids.index(n) for n in tok]],axis=1)-t[:,j]))<1e-5,'pooled')
            need(np.all(t[:,13]>=v.max(1)) and np.all(t[:,13]>=t[:,14]),'max')
        base=color(a['scores'],q)
        off=color(o['scores'],q)
        delta=margin(o['raw'].astype(float),q)-margin(a['raw'].astype(float),q)
        z=f64(a['product'])
        answers=[]
        for i,r in enumerate(q['cases']):
            def name(code,arm):
                return cols[code] if code>=0 else 'tie' if arm['scores'][i,13]==arm['scores'][i,14] else 'noncolour'
            answers.append(dict(case_id=r['case_id'],noun=r['noun'],role=r['role'],phrase=r['phrase'],order=r['order'],
                   frame=r['form'],base=name(base[i],a),off=name(off[i],o),z=z[i],delta=delta[i]))
        frames=[]
        for f in (0,1):
            use=np.arange(len(z))//4%2==f
            w=use&(base==white)
            other=use&(base>=0)&~w
            frames.append(dict(rate=rates[f],white=int(w.sum()),white_lost=int((w&(off!=base)).sum()),
                other=int(other.sum()),other_lost=int((other&(off!=base)).sum())))
        return frames,base,delta,z,answers

def test_detector(x,target):
    match=target[:,None]==np.arange(160)
    positive=np.where(match,x,np.inf)
    guard=np.where(match,0,np.abs(x))
    a=positive[:640].min(0)
    c=positive[640:1280].min(0)
    m=np.minimum(a,c)
    h=guard.max(0)
    old=guard[:640].max(0)
    fresh=guard[640:1280].max(0)
    extra=guard[1280:].max(0)
    need(np.isfinite(x).all(),'finite')
    return dict(m=m,h=h,a=a,c=c,old=old,fresh=fresh,extra=extra,worst=guard.argmax(0),
        old_ok=(a>0)&(old<=.1*a),new_ok=(m>0)&(np.maximum(old,fresh)<=.1*m),all_ok=(m>0)&(h<=.1*m))

def score(q,first):
    params=train()
    with np.load(D/'detector.npz') as saved:
        need(all(np.array_equal(saved[k],v) for k,v in params.items()),'frozen parameters')
    pilot,_,_,_,prior=batch(dict(q,cases=q['cases'][:192]),D/'pilot')
    test,base,delta,z,rows=batch(dict(q,cases=q['cases'][192:]),D/'test')
    white=q['design']['colors'].index('white')
    pairs=read_pairs()
    t=identity()
    stable=np.array([(base[t==j]==white).all() for j in range(160)])
    remains=stable[pairs].all(1)
    predictions=detectors(params)
    if first:np.savez(D/'outputs.npz',**predictions)
    with np.load(D/'outputs.npz') as saved:
        need(all(np.array_equal(saved[k],v) for k,v in predictions.items()),'outputs')
    y=np.concatenate([t,t,np.full(640,-1)])
    rowids=[x['case_id'] for path in [prev.D/'evaluation',D/'test',prev.D/'discovery',D/'pilot',bird.D/'test']
            for x in (read(path/'questions.json') if path.parent==prev.D else read(path/'questions.json')['cases'])]
    need(len(rowids)==len(set(rowids))==len(y),'guard ids')
    results=dict(pilot=pilot,test=test,old_pairs=len(pairs),retained=int(remains.sum()),methods={})
    details=[]
    joint=[dict(A=int(i),B=int(j),name_A=rows[i//2*8]['noun'],name_B=rows[j//2*8]['noun'],
          part=int(i%2),new_white=bool(match)) for (i,j),match in zip(pairs,remains)]
    for method in ('b33_product','single33','unit9998','b34_product','kernel33','square33'):
        both=[]
        for f in [0,1]:
            stats=test_detector(predictions[f'{method}_{f}'],y)
            both.append(stats)
            for j in range(160):
                row=dict(method=method,frame=f,target=j,noun=rows[j//2*8]['noun'],role=j%2,
                         worst_case=rowids[stats['worst'][j]],new_white=bool(stable[j]))
                row.update({k:v[j].item() for k,v in stats.items()})
                details.append(row)
        summary={}
        for key in ['old_ok','new_ok','all_ok']:
            good=both[0][key]&both[1][key]
            win=good[pairs].all(1)
            summary[key]=dict(targets=int(good.sum()),joint=int(win.sum()),stable=int((win&remains).sum()))
            for r,v in zip(joint,win):r[method+'_'+key]=bool(v)
        summary['passed']=bool(remains.sum()>=12 and summary['all_ok']['joint']>=.50*len(pairs)
             and summary['all_ok']['stable']>=.50*remains.sum())
        results['methods'][method]=summary
    with np.load(prev.D/'evaluation'/'base.npz') as old,np.load(prev.D/'evaluation'/'off.npz') as off:
        past=margin(off['raw'].astype(float),q)-margin(old['raw'].astype(float),q)
    a,c=read(prev.D/'conclusion.json')['linear']
    old_mean=np.bincount(t,weights=past)/4
    ia,ib=[(p//2*8+p%2)[:,None]+np.arange(4)*2 for p in pairs.T]
    need((t[ia]==pairs[:,0,None]).all() and (t[ib]==pairs[:,1,None]).all(),'paired effects')
    gap=delta[ia]-delta[ib]
    forecast={}
    for k,pred in [('zero',delta*0),('z',a-c*z),('old_mean',old_mean[t])]:
        err=pred[ia]-pred[ib]-gap
        forecast[k]=[rms(err),rms(err[:,:2]),rms(err[:,2:])]
        for row,values in zip(joint,err):
            for j,v in enumerate(values):row[k+'_error_'+str(j)]=float(v)
    results.update(forecast=forecast,forecast_pass=all(x<=.75*y for x,y in zip(forecast['z'],forecast['zero'])))
    host.write(D,results,prior+rows,joint,first)
    src.write_csv(D/'detectors.csv',details)

def read_pairs():
    import csv
    with (addr.D/'joint.csv').open(encoding='utf-8-sig') as f:
        selected=np.array([(int(r['first']),int(r['second'])) for r in csv.DictReader(f) if r['stable']=='True'])
    need(selected.shape==(57,2),'frozen stable pairs')
    return selected
