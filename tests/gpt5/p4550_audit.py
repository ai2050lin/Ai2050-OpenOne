"""Independent reductions over local P4550 outputs on the same host."""
from p4550_base import *
def rows(tag,table):
    with (D/tag/'local'/(table+'.csv')).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def audit():
    prev()
    stages=['sample','identity','link','predict','native','color','attention']
    idx={k:verify(k)for k in stages}
    for k in stages:
        p=read(D/k/'offline_plan.json')
        require(p['phase']==4550 and p['receipt']is None and all(idx[j]==h for j,h in p['dependencies'].items()),'plan')
    d=panel();items=d['items'];n=len(items)
    checks=defaultdict(int)
    def eq(a,b,k):
        require(np.isclose(float(a),float(b),rtol=1e-8,atol=1e-8),str((a,b,k)))
        checks[k]+=1
    def weights(group):
        ix=[i for i,v in enumerate(items)if v['group']==group or group=='core' and v['group'] in ['primary','same']]
        gen=[items[i]['genus']for i in ix]
        w=np.array([1./gen.count(g)for g in gen]);return np.array(ix),w/w.sum()
    ids=np.load(D/'identity/local/items.npz');old=read(SRC49/'roster/local/cases.json')['eval']['items']
    st=read(D/'link/local/species.json')
    for part,v in st.items():
        a=[i for i,s in enumerate(ids['ids'])if all(ids['all_'+part+'_'+str(h)][i,r,1]for h in [12,20]for r in [0,1])]
        require(ids['ids'][a].tolist()==v,'species')
        for l in [0,12,20]:
            row=next(x for x in rows('identity','identity')if x['part']==part and x['group']=='all' and x['hs']==str(l)and x['scope']=='2+')
            eq(int(row['exact']),ids['all_'+part+'_'+str(l)][:,:,1].prod(1).sum(),'lookup')
    z=np.load(D/'native/local/field.npz');design=read(D/'native/offline_plan.json')['design']
    h=z['qk'].astype(float);Y={}
    for k in z.files:require(np.isfinite(z[k]).all(),'finite')
    for style,arms in design['arms'].items():
        Y[style]={}
        for field,tag in [('S','native'),('R','fpRead')]:
            y=z[style+field].reshape(n,2,4,len(arms),-1)
            Y[style][tag]={a:y[:,:,:,j].astype(float)for j,a in enumerate(arms)}
    lookup={i:j for j,words in enumerate(p['choices'])for i in words}
    for row in rows('color','routes')+rows('color','enriched'):
        ix,w=weights(row['group']);r=int(row['reg']);tag=row['mode'];arm=row['arm']
        if row['group'] in ('extra','assay'):w=np.full(len(ix),1./len(ix))
        eq(row['n'],len(ix),'scope')
        a=dict(Y[row['style']][tag],alone=Y['alone'][tag]['F'])
        def delta(key):
            s=a[key][ix,r,:,:11];u=(s[:,0]+s[:,2]-s[:,1]-s[:,3])/2
            return u-u.sum(1,keepdims=True)/11
        F=delta('F');v=delta(arm)if arm!='interaction'else F-delta('01')+delta('00')-delta('10')
        den=w@np.sum(F**2,1)
        if den>0:
            eq(row['R'],1-(w@np.sum((v-F)**2,1))/den,'energy')
            eq(row['reverse'],1-(w@np.sum((v+F)**2,1))/den,'energy')
        if arm=='interaction':continue
        y=a[arm][ix,r];gold=np.array([items[j]['gold']*2 for j in ix])
        ok=(y[:,:,:11].argmax(2)==gold)&((y[:,:,:11]==y[:,:,:11].max(2,keepdims=True)).sum(2)==1)
        eq(row['correct'],ok.sum(),'color');eq(row['complete'],ok.all(1).sum(),'color')
        if tag=='native':
            eq(row['fullTop'],sum(val[13]>val[14]and lookup.get(int(val[11]))==g for val,g in zip(y.reshape(-1,15),gold.ravel())),'vocab')
    q=np.zeros((n*8,6,16))
    for i,doc in enumerate(d['styles']['name']):
        x,b,y,e=doc['pos'][:4]
        q[i]=np.log(np.exp(h[i,:,:,x:b]).sum(2)/np.exp(h[i,:,:,y:e]).sum(2))
    for row in rows('attention','attention'):
        if row['part']!='full':continue
        ix,w=weights(row['group']);r=int(row['reg']);k=design['probe'].index(row['arm'])
        off=8*int(row['model']=='ctrl')
        pred=q[:,k,off:off+8].mean(1).reshape(n,2,4)[ix,r]*[1,-1,-1,1]
        eq(row['rate'],w@score49(pred.sum(1)/4),'head');eq(row['slot'],w@score49(pred).mean(1),'head')
    pred=np.load(D/'predict/local/forecast.npz')
    obs=np.load(SRC49/'scored/local/byPair.npz')
    g=[v['genus']for v in old];w=np.array([1./g.count(t)for t in g]);w/=w.sum()
    for row in rows('predict','predict'):
        if row['group']!='all':continue
        m=row['model'];r=int(row['reg']);k=int(m=='ctrl');j=int(row['part']=='last')
        a=pred['hs'+row['hs']][:,r,:,:,k,:,:,j].astype(float).mean((3,4))
        val=(a[:,0,0]+a[:,1,1]-a[:,1,0]-a[:,0,1])/4
        b=obs['test'+m][:,r,0]
        # Forecast retained as float32, allow for final cast.
        require(abs(float(row['R'])-(1-w@((b-val)**2)/(w@(b*b))))<.0001,'forecast')
        checks['forecast']+=1
    log=(D/'native/local/output.log').read_text('utf8').splitlines()
    require('saving 41/41'in log[-1],'log')
    info={k:max(float(l.split(k+'=')[1].split()[0])for l in log)for k in ['elapsed_s','peak_MiB','shared_MiB']}
    out=dict(phase=4550,prior=PREV,success=idx,code={p.name:sha(p)for p in sorted(HERE.glob('p4550_*.py'))},checks=dict(checks),gpu=info,offline=True,independentNode=False,archived=False)
    dest=D/'final.json'
    if dest.exists():require(read(dest)==out,'drift')
    else:check_write(D,2**20);save(dest,out)
    print(dict(checks),info,sha(dest))
if __name__=='__main__':audit()
