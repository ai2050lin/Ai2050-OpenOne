"""Dev-only operator on name and joint states. Compare before/after part, transfer across forms."""
from p4487_common import *
import p4487_field as field
ROOT=BASE/'forecast';D=ROOT/'local';PF=ROOT/'preflight.json'
REF_FIELD='e6c5deb2fd82975d6f137799736ef912919e1abc5ca24eec392a800fc82fefbc'
def prior():field.prior();checkmod(field,REF_FIELD)
def design():
    return study(__file__,'forecast','部位共性和物种特异的两项系数可预测性',
       '部位共享的调制可由开发均值预报，物种特异的系数双差还需要联合前缀。',
       '对斜率组的两项系数做物种与部位双差。用物名处的物种差及部位之后首个共同位置的双差分别做核岭预报。',
       'Train only 47 different-reference dev genera. Test 85 family-disjoint same-reference genera, '
       'card and profile separately. Within each B31..33 and coefficient divide by dev interaction '
       'RMS, pooled. Unit L2 row, zero intercept, ridge .25, paired names stay together. Primary '
       'joint hs15 R>0.10, gain>=.05 with family lower>0 over each of zero, last embedding, mean '
       'name embedding and hs15 name only, both frames. Profile part-shared prediction by dev '
       'mean within name form R>0.1 lower>0 both. Other depths and coefficient groups, swapped '
       'names, product and centered color differences exploratory. 4000 cluster bootstrap seed4475. '
       'CPU 600s 384MiB outputs and <=4 GiB RAM.',
       getgrid(),dict(field=REF_FIELD,alpha=.25,bounds=BOUNDS,primary=15),['p4487_field.py'])
def run(q,s):save(D/'source.json',dict(parent=REF_FIELD,cases=digest(q)))
def states(l):
    orig=np.load(fresh.D/f'main_hs{l:02d}.npy',mmap_mode='r')[field.oldix()][:,[0,2]]
    x=np.concatenate([orig,np.load(field.D/f'prefix{l}.npy')])
    need(np.array_equal(x[:,0],x[np.arange(TOTAL)^4,0]),'future')
    return f64(x)
def vectors(q):
    em=np.load(fresh.D/'embeddings.npz');keys=em['keys'];val=f64(em['vectors'])
    table={k:v for k,v in zip(keys,val)}
    return np.array([np.mean([table[v['ids'][j]] for j in v['spans']['N']],0) for v in both(q)])
def byname(x):
    a=x.reshape(-1,2,2,2,x.shape[-1])
    return a[:,0,0]-a[:,0,1]
def predict(x,y):
    j=DEV//4
    z=x.reshape(TOTAL//4,-1)
    z=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
    a=z[:j];alpha=np.linalg.solve(a@a.T+.25*np.eye(j),y.reshape(TOTAL//4,-1)[:j])
    return (z[j:]@a.T@alpha).reshape(2,HOLD//8,2,-1)
def targets():
    fields={k:[] for k in ['A','B','z']};parts=[]
    for l in BLOCKS[:3]:
        data=np.load(field.D/f'unit{l}.npz')
        col=np.searchsorted(data['ix'],data['ids'][0])
        g,u,z=[f64(data[k][:,col]) for k in 'guz']
        sig=1/(1+np.exp(-g))
        for key,v in [('A',u*sig*(1+g*(1-sig))),('B',g*sig),('z',z)]:
            t=cross(v);scale=np.mean(t[:DEV//8]**2)**.5
            fields[key].append(t/scale)
            if key!='z':
                w=v.reshape(-1,2,2,2,field.K)
                parts.append((w[:,0]-w[:,1])/scale)
    out={k:np.concatenate(v,axis=-1) for k,v in fields.items()}
    out['coef']=np.concatenate([out['A'],out['B']],-1)
    out['color']=cross(center(np.load(field.D/'main.npy')))
    return out,np.concatenate(parts,-1)
def split(v):return v[DEV//8:].reshape(2,HOLD//8,*v.shape[1:])
def flat(v):return v.reshape(HOLD//8,-1)
def compare(t,y,x,f):return flow.prev.test_forecast(flat(t),flat(y),flat(x),f)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=logger(D,600) if first else lambda *a:None
    log('start',0,7)
    fam=getfam(q);tab=[];rep={};out,parts=targets()
    guess={k:{} for k in out};saved={}
    def add(key,x):
        for k,y in out.items():guess[k][key]=predict(x,y)
    add('mean',byname(vectors(q)))
    for i,l in enumerate(BOUNDS):
        x=states(l)
        add(f'n{l}',byname(x[:,0]))
        if l:add(f'j{l}',cross(x[:,1]))
        log('hs'+str(l),i+1,7)
    pred=np.broadcast_to(parts[:DEV//8].mean((0,1)),split(parts).shape)
    for i,label in enumerate(['card','profile']):
        m=split(parts)[i];common=compare(m,pred[i],np.zeros_like(m),fam)['R']
        rr=dict(common=common,results={});rep[label]=rr
        for k,y in out.items():
            t=split(y)[i];res={name:v[i] for name,v in guess[k].items()}
            res.update(zero=np.zeros_like(t),alias=res['j15'][:,::-1])
            refs={name:compare(t,res['j15'],v,fam) for name,v in res.items()}
            rr['results'][k]=dict(against=refs,passed=all(refs[k0]['passed'] for k0 in ['n0','mean','n15','zero']))
            if k=='coef':
                for name,v in res.items():
                    saved[label+'_'+name]=v
                    den=(flat(t)**2).sum(1);err=(flat(t-v)**2).sum(1)
                    for j,(d,e) in enumerate(zip(den,err)):
                        tab.append(dict(frame=label,method=name,family=str(fam[j]),genus=both(q)[DEV+j*8]['genus'],
                                       norm2=float(d),error2=float(e)))
                saved[label+'_true']=t
    rep['both']=all(r['results']['coef']['passed'] for r in [rep['card'],rep['profile']])
    rep['shared']=all(r['common'][0]>.10 and r['common'][1]>0 for r in [rep['card'],rep['profile']])
    if first:np.savez(D/'locked.npz',**saved)
    f=np.load(D/'locked.npz');need(all(np.array_equal(f[k],v) for k,v in saved.items()),'prediction')
    log('end',7,7)
    return rep,tab,[]
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
