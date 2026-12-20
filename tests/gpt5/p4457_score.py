"""Both natural-state cubes. Denominators always use the unchanged rows."""
from itertools import permutations
from p4457_run import (D,b,read,need,margin,color,np,cap,load_data,TARGET,PANELS,ARMS,rms)

CUBES={'CUG':('1100','0010','0001'),'ROZ':('1000','0100','0011')}
LABELS={k:a for names,arms in CUBES.items() for k,a in zip(names,arms)}
def inv(k):return format(int(k,2)^15,'04b')

def allocate(m,cube):
    parts={k:np.zeros_like(m['0000'],float) for k in cube}
    for order in permutations(cube):
        code='0000'
        for k in order:
            key=format(int(code,2)|int(LABELS[k],2),'04b')
            parts[k]+=(m[key]-m[code])/6
            code=key
    total=m['1111']-m['0000']
    need(np.allclose(sum(parts.values()),total,atol=1e-10,rtol=1e-10),'allocation')
    return parts

def ratios(delta,err,boot):
    a=boot@(err**2).reshape(len(boot[0]),-1).sum(1)
    b=boot@(delta**2).reshape(len(boot[0]),-1).sum(1)
    need((b>0).all(),'degenerate resample')
    return np.quantile(np.sqrt(a/b),[.025,.975]).tolist()

def describe(m,ix,boot):
    x={k:v[ix] for k,v in m.items()}
    y=x['1111']-x['0000']
    size=rms(y)
    need(size>0,'empty effect')
    info=dict(total=size,paths={},nonadditive={})
    for cube in CUBES:
        for key,term in allocate(x,cube).items():
            c=LABELS[key]
            rescue=x[inv(c)]-x['0000']
            only=x[c]-x['1111']
            info['paths'][key]=dict(share=float(term@y/(y@y)),rms=rms(term),rescue=rms(rescue),
               only_error=rms(only),rescue_ci=ratios(y,rescue,boot),only_ci=ratios(y,only,boot),
               passed=size>=.25 and max(rms(rescue),rms(only))<=.50*size)
        info['nonadditive'][cube]=rms(y-sum(x[k]-x['0000'] for k in CUBES[cube]))
    return info

def score(q):
    need(read(D/'questions.json')==q,'input')
    ids=sum(q['design']['choices'],[])
    cols=q['design']['colors']
    white=cols.index('white')
    tab=[]
    rep={}
    rng=np.random.default_rng(4457)
    pairs=[]
    for panel in PANELS:
        name,_,source,n=panel
        rows=q['cases'][len(tab):len(tab)+n]
        contexts=[]
        for path in (source/'natural_b34.npz',D/(name+'_closed_b34.npz')):
            with np.load(path) as f:
                data={k:f[k] for k in f.files}
                cap.verify(data)
                contexts.append(dict(post=cap.as_float(data['post'][0]),up=data['up'][0,:,TARGET],gate=data['gate'][0,:,TARGET]))
        m,h,z,answers={},{},{},{}
        for code in ARMS:
            r,o,u,g=map(int,code)
            a=load_data(panel,code)
            need(np.array_equal(a['up'],contexts[u]['up']) and np.array_equal(a['gate'],contexts[g]['gate']),'swap')
            need(np.array_equal(a['product'],cap.to_bits(cap.as_float(a['gate'])*cap.as_float(a['up']))),'product')
            if 'write' in a:need(np.array_equal(cap.to_bits(contexts[r]['post']+cap.as_float(a['write'])),a['states'][0]),'sum')
            t=a['scores']
            v=a['raw'].astype(float)
            need(v.shape==(n,48) and t.shape==(n,16) and np.isfinite(v).all() and np.isfinite(t).all(),'shape')
            for i,group in enumerate(q['design']['choices']):
                pooled=np.logaddexp.reduce(v[:,[ids.index(k) for k in group]],axis=1)
                need(np.max(np.abs(pooled-t[:,i]))<1e-5,'pool')
            need(np.all(t[:,13]>=t[:,14]) and np.all(t[:,13]>=v.max(1)),'top')
            for i,token in enumerate(t[:,11]):
                if token in ids:need(t[i,13]==v[i,ids.index(token)],'raw')
            m[code]=margin(v,q)
            h[code]=color(t,q)
            answers[code]=[cols[j] if j>=0 else 'tie' if t[i,13]==t[i,14] else 'noncolour' for i,j in enumerate(h[code])]
            z[code]=cap.as_float(a['product']).astype(float)
        boot=rng.multinomial(n//8,[8/n]*(n//8),size=2000)
        frames={}
        for f in [-1,0,1]:
            ix=np.array([f<0 or r['form']==f for r in rows])
            need(all(len(set(r['noun'] for r in rows[i:i+8]))==1 for i in range(0,n,8)),'clusters')
            entry=describe(m,ix,boot)
            base=h['0000']
            entry['arms']={}
            for k,v in h.items():
                eligible=ix&(base>=0)
                lost=eligible&(v!=base)
                record=dict(n=int(eligible.sum()),lost=int(lost.sum()),white=int((eligible&(base==white)).sum()),
                           white_lost=int((lost&(base==white)).sum()),white_gained=int((ix&(base!=white)&(v==white)).sum()))
                if name=='birds':
                    true=np.array([r['gold'] for r in rows])
                    record.update(hits=int((ix&(v==true)).sum()),correct_lost=int((lost&(base==true)).sum()),
                        corrected=int((ix&(base!=true)&(v==true)).sum()))
                entry['arms'][k]=record
            frames[str(f)]=entry
        rep[name]=frames
        if name=='food':
            ix=np.array(read(b.D/'conclusion.json')['pair_ids'])
            need(ix.shape==(80,2),'pairs')
            for i,j in ix:
                pair=dict(first=rows[i]['case_id'],second=rows[j]['case_id'])
                for k in ARMS:pair[k]=float((m[k][i]-m['0000'][i])-(m[k][j]-m['0000'][j]))
                pairs.append(pair)
            rep['pair_RMS']={k:rms(np.array([r[k] for r in pairs])) for k in ARMS}
        for i,r in enumerate(rows):
            x={key:r[key] for key in ('case_id','noun','form','order','phrase')}
            x.update(panel=name,reference=cols[r['gold']] if name=='birds' else '')
            for k in ARMS:
                x[k+'_M']=m[k][i]
                x[k+'_z']=z[k][i]
                x[k+'_answer']=answers[k][i]
            tab.append(x)
    rep['all_cells']={k:all(rep[p][f]['paths'][k]['passed'] for p in ['food','birds'] for f in ['0','1']) for k in LABELS}
    return rep,tab,pairs
