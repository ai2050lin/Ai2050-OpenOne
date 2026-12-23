"""Independent same-host readback of P4553 local data, cross-stage checks and manifest."""
from p4553_base import *
from p4553_edge import KEYS,PRED
from p4553_natural import docs53
from collections import Counter
def audit():
    prev()
    tags='material natural signal identity relative link edge measure counter score stamp overlap'.split()
    success={k:verify(k)for k in tags}
    for k in tags:
        p=read(D/k/'offline_plan.json')
        require(not p['environment']['archive'] and p['receipt'] is None and p['phase']==4553 and all(success[x]==h for x,h in p['dependencies'].items()),'lineage')
    tests=Counter()
    def eq(x,y,k,tol=1.e-8):
        require(np.isclose(float(x),float(y),rtol=tol,atol=tol),str([x,y,k]));tests[k]+=1
    def load(stage,name):return np.load(D/stage/'local'/(name+'.npz'))
    mat=roster53();bank=mat['bank'];docs=read(D/'natural/local/inputs.json')
    require(docs53(mat)==docs,'text')
    n=load('natural','field');e=load('edge','field')
    stamps=load('stamp','response')
    for f in (n,e,stamps):
        for k in f.files:require(np.isfinite(f[k]).all(),k)
    items=docs['test'];sel=read(D/'edge/local/sample.json')
    sample=[items[i]for i in sel]
    require(np.array_equal(n['pairs'].reshape(-1,8,15)[sel].reshape(-1,15),e['score'][:,0]),'replay')
    require(np.array_equal(n['qk'][sel].reshape(-1,16,2),e['qk'][:,0]),'replay QK')
    for i,v in enumerate(items):
        a=docs['pairs'][i*8:i*8+8]
        for j,row in enumerate(a):
            x,b,y,h,t,_,u,f=row['pos'];other=a[j^4]
            require(row['ids'][t:]==other['ids'][other['pos'][4]:]and not set(row['ids'][t:u])&set(row['ids'][x:b]+row['ids'][y:h]),'fixed')
    @lru_cache(None)
    def group0(name,small=True):
        batch=sample if small else items
        def match(v):
            return {'all':v['changed'],'changedSame':v['changed']and v['same'],'changedDiff':v['changed']and not v['same'],
              'other':not v['changed'],'plain':v['changed']and v['plain'],'listLength':v['changed']and v['matchList'],'cueLength':v['changed']and v['matchCue'],
              'lengths':v['changed']and v['matchCue']and v['matchList'],'new':v['changed']and min(v['subj'])>=164,
              'freshFam':v['changed']and not v['priorMain'],'fullClear':v['changed']and v['allClear']}[name]
        ix=np.array([j for j,v in enumerate(batch)if match(v)])
        g=[batch[j]['genus']for j in ix]
        w=np.array([1/g.count(a)for a in g])
        return ix,w/w.sum()
    # No use of population bootstrap helpers in these recalculations.
    for key in ['full','same']:
        out=load('identity','identity')
        for row in csv53('identity','permutation'):
            if row['pool']!=key or row['group']not in ['changed','newChanged','eval']:continue
            vals=out[key+row['part']+'stable'][int(row['test']!='strict')]
            mask=[(not v['dev'])and out[key][j]>=2 and (row['group']=='eval'or not v['retained'])and(row['group']!='newChanged'or v['id']>=164)for j,v in enumerate(bank)]
            eq(row['passed'],vals[mask].sum(),'three')
    rr=load('relative','matrices')
    for row in csv53('relative','relative'):
        mask=rr[row['group']+'Mask'];m=rr[row['method']]
        eq(row['passed'],np.trace(m[mask][:,mask]),'relative')
        eq(row['expect'],(m[mask].sum(1)/out['full'][mask]).sum(),'permutation')
    y=n['pairs'][:,:11].astype(float).reshape(-1,2,4,11)
    gold=np.array([v['gold']*2 for v in items])
    ok=(y.argmax(-1)==gold[:,None])&((y==y.max(-1,keepdims=True)).sum(-1)==1)
    def signed0(x):
        return (x[:,:,0]+x[:,:,3]-x[:,:,1]-x[:,:,2])/4
    odds=n['qk'][...,0].astype(float).reshape(-1,2,4,2,8).mean(-1)
    delta=signed0(odds)
    for row in csv53('signal','joint'):
        i,w=group0(row['group'],False)
        eq(row['eight'],ok[i].all((1,2)).sum(),'natural')
        eq(row['stable'],(delta[i,: ,0]>1.e-11).all(1).sum(),'stable')
        eq(row['absolute'],(odds[i,:,:,0]*np.array([1,-1,-1,1])>1.e-11).all((1,2)).sum(),'slots')
    # Rebuild pair contrasts from grouped logits and test intervention denominators.
    def diff(y):
        z=y.astype(float).reshape(-1,2,4,len(KEYS),11)
        v=(z[:,:,0]-z[:,:,1]+z[:,:,2]-z[:,:,3])/2
        return v-v.mean(-1,keepdims=True)
    trueD=signed0(e['qk'][...,0].astype(float).reshape(-1,2,4,len(KEYS),2,8).mean(-1))
    dat=dict(color=diff(e['score'][...,:11]),fp=diff(e['fp']),D=trueD[...,0:1],ref=trueD[...,1:2])
    loss={k:((v-v[:,:,:1])**2).sum(-1)for k,v in dat.items()}
    for row in csv53('measure','effects'):
        ix,w=group0(row['group']);k=KEYS.index(row['arm'])
        z=loss[row['read']][ix,int(row['reg'])]
        eq(row['G'],1-(w@z[:,k])/(w@z[:,1]),'gain')
    for row in csv53('measure','comparison'):
        ix,w=group0(row['group']);z=loss[row['read']][ix,int(row['reg'])]
        eq(row['gap'],w@(z[:,KEYS.index(row['b'])]-z[:,KEYS.index(row['a'])])/(w@z[:,1]),'gap')
    for l in '01':
        idx=e['idx'+l];a=e['unit'+l];b=e['oracle'+l];col=e['coord'+l];v=e['score'+l]
        require((np.diff(np.sort(a,1),axis=1)>0).all()and(np.diff(np.sort(b,1),axis=1)>0).all(),'distinct units')
        x=np.array([len(set(ai)&set(bi))for ai,bi in zip(a,b)])
        eq((x!=v[:,0,4]).sum(),0,'top256')
        require(np.all(e['source'+l]<col[:,1:2])and np.all(e['source'+l]>=col[:,2:3]),'earlier')
        power=e['total'+l]
        for row in csv53('measure','forecast'):
            if row['block']!=l or row['group']!='all'or row['scope']!='whole':continue
            ix,w=group0('all');m=col[:,0]//4==int(row['reg']);k=PRED.index(row['method'])
            def avg(rate):return w@(np.bincount(idx[m],rate[m])/np.bincount(idx[m]))
            eq(row['energy'],avg(v[:,k,5])/avg(power),'activation')
            eq(row['hit'],avg(v[:,k,4])/256,'activation')
        for method in ['unit','oracle']:
            term=e[method+l][col[:,1]==col[:,3]].reshape(-1,8,256)
            same=np.array([np.mean([len(set(k[j])&set(k[j+4]))/256 for j in range(4)])for k in term])
            row=next(r for r in csv53('overlap','overlap')if r['block']==l and r['method']==method and r['group']=='all')
            eq(row['context'],group0('all')[1]@same,'overlap')
    iso=load('counter','forecast')['odds'].astype(float).reshape(-1,2,4,2,4,2,8)
    pred=signed0(iso).mean((2,5))
    actual=trueD[:,:,[KEYS.index(k)for k in ['F','cut','list','both']]]
    for row in csv53('score','scores'):
        ix,w=group0(row['group']);r=int(row['reg']);k=['F','cut','list','both'].index(row['arm']);h=int(row['head'])
        def get(z):
            if row['task']=='change':return z[ix,1,k,h]-z[ix,0,k,h]
            return z[ix,r,k,h]-(z[ix,r,0,h]if row['task']=='effect'else 0)
        a,b=get(actual),get(pred)
        eq(row['R'],1-(w@((a-b)**2))/(w@(a*a)),'prediction')
        eq(row['agree'],w@np.where(abs(a*b)<1.e-11,.5,(a*b>0)*1.),'prediction')
    runtime={}
    for k in ['natural','edge','counter','stamp']:
        lines=(D/k/'local/output.log').read_text('utf8').splitlines();require('saving'in lines[-1],'log')
        runtime[k]={field:max(float(z.split(field+'=')[1].split()[0])for z in lines)for field in ['peak_MiB','elapsed_s','shared_MiB']}
    final=dict(phase=4553,success=success,code={x.name:sha(x)for x in sorted(HERE.glob('p4553_*.py'))},parent=PREV,archived=False,independentNode=False,offline=True,runtime=runtime,tests=dict(tests))
    dest=D/'final.json'
    if dest.exists():require(read(dest)==final,'manifest')
    else:check_write(D,2**20);save(dest,final)
    print(sum(tests.values()),tests,runtime,sha(dest))
if __name__=='__main__':audit()
