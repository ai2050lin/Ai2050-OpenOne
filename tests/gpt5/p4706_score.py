"""P4706. Resample whole groups, preserving both cues and both contexts."""
from p4706_predict import *
W=np.vstack((np.ones(32),np.random.default_rng(4706).multinomial(32,np.ones(32)/32,4000)))
def total(x):return W@x.reshape(32,-1).sum(1)
def ci(a):
    assert np.isfinite(a).all()
    return [float(a[0]),*np.quantile(a[1:],[.025,.975]).tolist()]
def cos(a,b):return ci(total(a*b)/np.sqrt(total(sq(a))*total(sq(b))))
def deriv(z,k):return center(z[k+'p'].astype(float)-z[k+'m'])/.2
def targets(z):return parts(deriv(z,'S'),center(z['goal'].astype(float)-z['base']))
def predict(pre):
    data={key:split(pred)for key,pred in pre.items()}
    for key,p in data.items():
        u=p['u'] if key=='mean' else unit(p['u'])
        p['u']=u
        r=p['r']-u*(p['r']*u).sum(1,keepdims=True)
        p['rebuild']=u*p['a']*np.sqrt(sq(p['d']))+r
        p['robust']=u*p['b']+r
        p['parallel']=u*p['b']
        p['dir']=u*data['mean']['b']
    return data
def assess(z,doc,pre):
    real=targets(z);data=predict(pre)
    sg=np.array([1 if r['chosen'] else -1 for r in doc['rows']])[:,None]
    def agg(x,mode):
        if mode=='all':return x
        if mode=='group':return (x*sg).reshape(32,16,-1).mean(1)
        a=x[np.where(np.arange(512)&2==0)[0]]
        b=x[np.where(np.arange(512)&2!=0)[0]]
        return (a+b)/2 if mode=='shared'else (a-b)/2
    def one(key,mode='all'):
        target=key if key in real else 'J'
        y=agg(real[target],mode)
        def err(x):return total(sq(y-agg(x,mode)))
        den=err(data['mean'][target])
        r={k:1-err(p[target if k in ['mean','frame']else key])/den for k,p in data.items()}
        gains={}
        for k in ['h0','h8','h14']:
            gains[k]={name:ci(r[k]-r[name])for name in ['frame','h0','base'+k[1:]]}
            gains[k]['pass']=bool(r[k][0]>0 and gains[k]['frame'][1]>0 and (k=='h0'or gains[k]['h0'][1]>0))
        return dict(R={k:ci(x) for k,x in r.items()},gains=gains,den=float(den[0]))
    stats={k:one(k)for k in data['mean']}
    for mode in ['group','shared','delta']:
        for key in ['J','d','robust']:stats[key+'_'+mode]=one(key,mode)
    d2=sq(real['d']).flatten();a2=sq(real['a']).flatten()
    stats['diagnostic']=dict(minD=float(np.sqrt(d2.min())),medianD=float(np.sqrt(np.median(d2))),lowA=float(a2[d2.argsort()[:51]].sum()/a2.sum()),
        orthShare=ci(total(sq(real['r']))/total(sq(real['J']))),parallel=cos(real['J'],real['d']))
    return stats
def four(z):
    j,k=deriv(z,'A'),deriv(z,'B')
    i=np.flatnonzero((np.arange(512)&2)==0)
    aa,ab,ba,bb=j[i],k[i],k[i^2],j[i^2]
    v=dict(common=(aa+ab+ba+bb)/4,receiver=(aa+ab-ba-bb)/4,
           input=(aa-ab+ba-bb)/4,joint=(aa-ab-ba+bb)/4)
    e={key:total(sq(x)) for key,x in v.items()}
    varying=e['receiver']+e['input']+e['joint']
    tr=z['trace'].astype(float)
    return dict(total={k:ci(y/sum(e.values())) for k,y in e.items()},
        varying={k:ci(y/varying)for k,y in e.items()if k!='common'},
        gap=ci((e['receiver']-e['input'])/varying),den=float(varying[0]),
        layers=(tr[:,:,5].sum(1)/(tr[:,:,1]**2).sum(1)).tolist(),
        inputCos=ci(total(tr[:,:,5].T)/total(tr[:,:,1].T**2)),
        fixedWriter=cos(np.c_[aa,ab],np.c_[ba,bb]),fixedReceiver=cos(np.c_[aa,bb],np.c_[ab,ba]),
        across=cos(aa,bb),J=cos(deriv(z,'S')[i],deriv(z,'S')[i^2]),d=cos(targets(z)['d'][i],targets(z)['d'][i^2]))
def behavior(z,cal,doc):
    hit=z['natural'].argmax(1)
    pick=np.array([v['chosen']for v in doc['rows']])
    want=cal.argmax(1)[np.arange(512)//16*3+2*(~pick)]
    other=want[np.arange(512)^1]
    out={}
    for k,ix in [('first',pick),('other',~pick)]:
        m=ix&(want!=other)
        out[k]=dict(n=int(m.sum()),net=ci(total(((hit==want)*1.-(hit==other))*m)/total(m)))
    out['pass']=bool(min(out[x]['net'][1]for x in ('first','other'))>0)
    return out
modes=['literal','near','letter','null']
def three(z,cal,doc,f):
    rows=[x for x in doc['three']if x['fam']==f]
    single=cal.argmax(1).reshape(32,3)
    out={}
    for mode,key in enumerate(modes):
        ids=np.array([j for j,r in enumerate(rows)if r['mode']==mode])
        prompts=[rows[i]for i in ids]
        ref=np.array([[single[r['g'],r['order'][(r['slot']+j)%3]]for j in range(3)]for r in prompts])
        valid=ref.min(1)!=ref.max(1)
        guess=z['natural'][ids].argmax(1)
        hit=guess[:,None]==ref
        u=center(z['V'][ids]-z['inv'][ids]);t=center(z['goal'][ids]-z['back'][ids])
        def behavior(idx=0,select=valid):
            net=(1.5*hit[:,idx]-.5*hit.sum(1))*select
            return total(net)/total(select)
        cue=np.array([r['cue'] for r in prompts])
        out[key]=dict(n=int(valid.sum()),hits=int((hit[:,0]&valid).sum()),behavior=behavior(),wrong=behavior(1),C=total(u*t)/288,
              cosine=total(u*t)/np.sqrt(total(sq(u))*total(sq(t))),
              words=[ci(behavior(0,valid&(cue==i))) for i in range(3)])
    ans={}
    for key,x in out.items():
        contrast={k:ci(x[k]-out['null'][k])for k in ['behavior','C','cosine']}
        row={k:ci(v)if isinstance(v,np.ndarray)else v for k,v in x.items()}
        row.update(against=contrast,passed=bool(key!='null'and all(min(row[k][1],contrast[k][1])>0 for k in ('behavior','C'))))
        ans[key]=row
    return ans
def score(tag):
    root=R/tag[0]
    doc=read(R/f'{tag}.json')
    z=dict(np.load(root/'test.npz'));cal=np.load(root/'cal.npy')
    res=dict(cross=four(z),pred=assess(z,doc,dict(np.load(root/'pred.npz'))),gate=behavior(z,cal,doc),tri=[])
    for i in range(3):
        path=root/f'tri{i}.npz'
        if path.exists():res['tri'].append(three(dict(np.load(path)),cal,doc,i))
    if len(res['tri'])==3 and (root/'done.json').exists():write(R/f'{tag}_stats.json',res)
    print(tag,res['gate'],res['cross']['gap'],{k:round(v[0],4)for k,v in res['cross']['total'].items()})
    print('key  frame hs0 hs8 hs14 pass')
    for k,x in res['pred'].items():
        if k=='diagnostic':continue
        print(k,*[round(x['R'][j][0]*100,2)for j in ['frame','h0','h8','h14']],*[j for j in x['gains']if x['gains'][j]['pass']])
    for f in res['tri']:
        print([(k,round(x['behavior'][0],3),round(x['cosine'][0],3),x['passed'])for k,x in f.items()])
    return res
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:score(tag)
