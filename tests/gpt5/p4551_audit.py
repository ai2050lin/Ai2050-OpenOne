"""P4551. Independent reduction of saved observables, same host, no second model run."""
from p4551_base import *
from p4551_native import ARMS
from collections import Counter
def table(a,k):
    with (D/a/'local'/(k+'.csv')).open(encoding='utf-8-sig')as z:return list(csv.DictReader(z))
def audit():
    prev()
    stages=['roster','input','native','measure','identity','dose','terminal','context','trials']
    values={k:verify(k)for k in stages}
    for k in stages:
        p=read(D/k/'offline_plan.json')
        require(p['phase']==4551 and p['receipt']is None and p['environment']['archive']==False and all(values[a]==h for a,h in p['dependencies'].items()),'scope')
    tests=Counter()
    def eq(a,b,tag):
        require(np.isclose(float(a),float(b),atol=1.e-8,rtol=1.e-8),str((a,b,tag)))
        tests[tag]+=1
    items=roster()['items'];n=len(items)
    field=np.load(D/'native/local/field.npz');t=np.load(D/'measure/local/effects.npz')
    prior=np.load(SRC49/'test/local/field.npz')['score'].reshape(-1,8,15)
    by=field['score'].reshape(n,8,-1,15)
    k0=[v['pair']for v in items[103:]]
    require(np.array_equal(by[103:,:,0],prior[k0]),'additional 48 natural replay')
    controls=read(D/'measure/local/control.json')
    require(controls['maxD']<2.e-5 and not any(v for k,v in controls.items()if k!='maxD'),'replay')
    for name in field.files:
        x=field[name]
        require(np.isfinite(unpack(x) if x.dtype==np.uint16 else x).all(),name)
    def membership(k,e):
        tag=e['group'];core=tag in ['primary','same']
        full=core or tag=='aligned'
        return {'core':core,'equal':full and e['matched'],'plain':core and e['plain'],'eqSame':full and e['matched']and e['gold'][0]==e['gold'][1],
            'different':tag=='primary','same':tag=='same','assay':tag=='assay','extra':tag=='extra'}[k]
    @lru_cache(None)
    def cut(k):
        ix=np.array([i for i,v in enumerate(items)if membership(k,v)])
        gs=[items[i]['genus']for i in ix]
        w=np.ones(len(ix))if k in ['assay','extra']else np.array([1./gs.count(a)for a in gs])
        return ix,w/w.sum()
    lut={t0:j for j,choices in enumerate(p['choices'])for t0 in choices}
    arms=ARMS+['phrase'];F=field['fp'].reshape(n,8,len(arms),11)
    scores=dict(native=by[...,:11],fpRead=F)
    for row in table('measure','counts'):
        r=int(row['reg']);ix,w=cut(row['group']);j=arms.index(row['arm'])
        gold=np.array([items[i]['gold']*2 for i in ix])
        z=scores[row['mode']][ix,4*r:4*r+4,j]
        ok=(z.argmax(2)==gold)&((z==z.max(2,keepdims=True)).sum(2)==1)
        eq(row['correct'],ok.sum(),'correct');eq(row['all4'],ok.all(1).sum(),'correct')
        if row['mode']=='native':
            full=sum(lut.get(int(v[11]))==g and v[13]>v[14] for v,g in zip(by[ix,4*r:4*r+4,j].reshape(-1,15),gold.ravel()))
            eq(row['fullVocab'],full,'vocab')
    for name,z in scores.items():
        vals=z.astype(float).reshape(n,2,4,len(arms),11)
        d0=vals[:,:,0]+vals[:,:,2]-vals[:,:,1]-vals[:,:,3]
        delta=(d0-d0.mean(3,keepdims=True))/2
        require(np.max(abs(delta-t[name]))<1e-10,'order')
        for row in table('measure','color'):
            if row['mode']!=name:continue
            r=int(row['reg']);k=arms.index(row['arm']);ix,w=cut(row['group'])
            e=((delta[ix,r]-delta[ix,r,:1])**2).sum(2)
            eq(row['gain'],1-(w@e[:,k])/(w@e[:,1]),'gain')
            if k in (7,9,11):
                eq(row['gap'],(w@(e[:,k+1]-e[:,k]))/(w@e[:,1]),'wrong')
    odds=field['qk'][...,0].astype(float).reshape(n,2,4,len(ARMS),2,8).mean(-1)
    for row in table('measure','attention'):
        r=int(row['reg']);k=arms.index(row['arm']);ix,w=cut(row['group'])
        s=odds[ix,r,:,:,int(row['model']=='ctrl')]*np.array([1,-1,-1,1])[None,:,None]
        c=s.mean(1)
        eq(row['rate'],w@score49(c[:,k]),'heads');eq(row['slot'],w@score49(s[:,:,k]).mean(1),'heads')
        eq(row['gain'],1-(w@((c[:,k]-c[:,0])**2))/(w@((c[:,1]-c[:,0])**2)),'heads')
    # Check RMS scaling and the isolated first-piece cut. The two orders of each donor have one prefix.
    meta=np.load(D/'dose/local/dose.npz')
    dose=meta['corrected'].reshape(n,8,2,2,5).astype(float)
    require(np.array_equal(meta['corrected'][:,:,2:],field['dose'][:,:,2:]),'unchanged interventions')
    require(np.max(abs(meta['corrected'][:,:,:2]/meta['expected']-1))<2e-6,'checked sources')
    require(np.max(abs(dose[...,0,2]/dose[...,1,2]-1))<.025,'equal dose')
    require(np.array_equal(dose[:,:,:,0,:2],dose[:,np.arange(8)^1][:,:,:,1,:2]),'donor pairing')
    names=roster()['styles']['alone']
    widths=[v['pos'][6]-v['pos'][4] for j,v in enumerate(names)if j%4<2]
    begins=np.cumsum([0]+widths)[:-1];single=field['single']
    require(sum(widths)==len(single)and np.array_equal(single[begins,0],single[begins,1]),'isolated')
    isolation=np.load(D/'identity/local/isolated.npz')
    for row in table('identity','pairs'):
        ix,w=cut(row['group'])
        eq(row['paired'],w@score49(isolation[row['part']][ix]),'isolated')
    for row in table('identity','transfer'):
        ix,w=cut(row['group']);r=int(row['reg']);j=ARMS.index(row['arm'])
        q=by[ix,4*r:4*r+4,:,:11].astype(float)
        a=q-q[:,:,:1];e=np.sum((a-a.mean(3,keepdims=True))**2,3).mean(1)
        eq(row['benefit'],(w@(e[:,j+1]-e[:,j]))/(w@e[:,1]),'transfer')
    data=np.load(D/'input/local/retrieval.npz')
    for row in table('input','input'):
        if row['group']!='all':continue
        hit=data['all_'+row['model']][:,:,1]
        eq(row['count'],hit.prod(1).sum(),'input')
    end=field['terminal'].reshape(n,2,2,2,2,5120)
    a=np.array([v['ids'][v['pos'][5]]for v in names]).reshape(n,2,2,2)
    use=a[:80,0,0,0]==a[:80,0,0,1]
    x=end[:80,0][use]
    eq(use.sum(),72,'repeated')
    eq((x[:,:,0,1]!=x[:,:,1,1]).any(-1).sum(),0,'repeated')
    eq((x[:,:,0,0]!=x[:,:,1,0]).any(-1).sum(),144,'repeated')
    from p4551_context import TAGS
    alt=np.load(D/'context/local/field.npz')
    for k in alt.files:require(np.isfinite(alt[k]).all(),k)
    rawQ=alt['qk'][...,0].reshape(n,2,4,6,2,8).astype(float).mean(-1)
    for row in table('trials','crossover'):
        ix,w=cut(row['group']);r=int(row['reg']);t0=int(row['head']=='ctrl')
        def contrast(v):
            z=v[ix,r,:,:,t0]
            return (z[:,0]+z[:,3]-z[:,1]-z[:,2])/4
        old=contrast(odds);cur=contrast(rawQ)
        for key,arm,op in [('Xloss','X','Y'),('Srise','S','W')]:
            v=old[:,ARMS.index(arm)]-old[:,ARMS.index(op)]
            u=cur[:,TAGS.index(arm)]-cur[:,TAGS.index(op)]
            eq(row[key],w@(v-u if arm=='X'else u-v),'crossover')
    for row in table('trials','color'):
        if row['mode']!='native':continue
        r=int(row['reg']);ix,w=cut(row['group']);k=row['scene']
        arr=by if k=='old'else alt[k+'S'].reshape(n,8,6,15)
        gold=np.array([items[i]['gold']*2 for i in ix])
        z=arr[ix,4*r:4*r+4,(ARMS if k=='old'else TAGS).index(row['arm']),:11]
        ok=(z.argmax(2)==gold)&((z==z.max(2,keepdims=True)).sum(2)==1)
        eq(row['correct'],ok.sum(),'extra color')
    runtime={}
    for job in ['native','context']:
        log=(D/job/'local/output.log').read_text('utf8').splitlines()
        require('saving 41/41'in log[-1],'log')
        runtime[job]={k:max(float(l.split(k+'=')[1].split()[0]) for l in log)for k in ['peak_MiB','elapsed_s','shared_MiB']}
    result=dict(phase=4551,parent=PREV,success=values,code={f.name:sha(f)for f in sorted(HERE.glob('p4551_*.py'))},offline=True,archived=False,independentNode=False,tests=dict(tests),oldRows=824,otherReplay=384,runtime=runtime)
    dest=D/'final.json'
    if dest.exists():require(read(dest)==result,'manifest')
    else:check_write(D,2**20);save(dest,result)
    print('checks',sum(tests.values()),dict(tests),runtime,sha(dest))
if __name__=='__main__':audit()
