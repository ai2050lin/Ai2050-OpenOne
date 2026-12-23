"""P4556 independent reductions on the same device's frozen artifacts; no model access."""
from p4556_base import *
def run():
    prev()
    tags='material internal frames identify readout bridge focus transfer stress predict stable permutation replay pieces'.split()
    success={k:verify(k)for k in tags};checks=Counter();times={}
    def eq(a,b,k):
        require(np.allclose(np.asarray(a,float),b,rtol=2e-8,atol=1e-8),k+str(a)[:45]+' '+str(b)[:45]);checks[k]+=1
    fail=D/'calls/local';bad=read(fail/'index.json');fp=read(fail.parent/'offline_plan.json')
    require(bad['state']=='failed'and 'StopIteration'in bad['error']and bad['files']==files(fail)and
        bad['plan']==sha(fail.parent/'offline_plan.json')and all(sha(HERE/k)==v for k,v in fp['code'].items()),'negative record')
    first=D/'early/local';err=read(first/'index.json')
    require(err['state']=='failed'and 'too many values to unpack'in err['error']and err['files']==files(first)and
        err['plan']==sha(first.parent/'offline_plan.json')and all(sha(HERE/k)==v for k,v in read(first.parent/'offline_plan.json')['code'].items()),'early record')
    oldSplit=D/'split/local';record=read(oldSplit/'index.json')
    require(record['state']=='failed'and 'partitions'in record['error']and record['files']==files(oldSplit)and
        record['plan']==sha(oldSplit.parent/'offline_plan.json')and all(sha(HERE/k)==v for k,v in read(oldSplit.parent/'offline_plan.json')['code'].items()),'partition record')
    for k in tags+['early']:
        p=read(D/k/'offline_plan.json');env=p['environment']
        require(p['receipt']is None and p['phase']==4556 and p['offline']and not any(env[j]for j in ['archive','query','weight_change'])and all(success[j]==h for j,h in p['dependencies'].items()),'plan')
        if p['design'].get('cuda'):
            d=D/k/'local';lines=(d/'output.log').read_text('utf8').splitlines()
            require(('saving'in lines[-1]or k=='early')and sum(' B'in l for l in lines)==(16 if k in ['early','replay']else 40)and read(d/'runtime.json')['plan']==sha(d.parent/'offline_plan.json'),'log')
            times[k]={key:max(float(z.split(key+'=')[1].split()[0])for z in lines)for key in ['peak_MiB','elapsed_s','shared_MiB']}
            if k=='early':continue
            x=field(k);require(all(np.isfinite(x[v]).all()for v in x),'finite')
            if 'replay'in x:require(not x['replay'].any(),'suffix')
    doc=data();sub=doc['subjects'];pairs=doc['pairs']
    ij=np.array([v['ids']for v in pairs]);a,b=ij.T;truth=np.array([v['gold'] for v in sub])
    for j,r in enumerate(read(D/'frames/local/frame.json')['rows']):
        row=doc['rows'][j];s=r['pos'][4];o=row['pos'][4]
        require(row['ids'][o:]==r['ids'][s:] and r['pos'][7]-r['pos'][5]==7,'span')
        checks['aligned']+=1
    def wts(tag,entries=pairs,keep=None):
        ids=np.array([v['part']==tag['panel']and(tag['kind']=='all'or v['same']==(tag['kind']=='same'))for v in entries])
        if keep is not None:ids&=keep
        counts=Counter(r['genus']for r,z in zip(entries,ids)if z)
        return np.array([1/(len(counts)*counts[r['genus']])if z else 0 for r,z in zip(entries,ids)])
    original=field('internal');early=field('replay');core=original['score']
    ref=np.load(SRC55/'dose/local/field.npz')['score'][218:,...,0,:]
    require(np.array_equal(core[ij[:289],:,:,0].transpose(0,2,3,1,4),ref),'replay')
    require(np.allclose(early['gram16'][:2],original['gram16'][[0,5]],atol=2e-5,rtol=0),'early')
    for stage,f,names,file in [('identify',original,'F cut last rest prefix first second','binary'),
        ('pieces',early,'F first pair01 pair23 tail47 intraWord acrossWord adjacent far uniform keepAttention keepMLP','matched')]:
        x=f['sim'];names=names.split()
        for row in table(stage,file):
            if row['arm']not in names or row['pool']!='mean':continue
            j=names.index(row['arm'])
            eq(row['match'],wts(row)@(x[j]>0).mean(1),'match')
    order='F cut last rest prefix first second repairName repairSuffix repairLast'.split()
    for row in table('readout','behavior'):
        idx=[j for j,t in enumerate(sub)if t['part']==row['panel']]
        y=core[idx,:,:,order.index(row['arm']),:11];known=truth[idx,None,None]
        good=(y.argmax(-1)==known)&((y==y.max(-1,keepdims=True)).sum(-1)==1)
        eq(row['correct'],good.sum(),'top')
    x=core[...,:11].astype(float);r=(x[a]-x[b]).mean(1)
    mse=np.var(r-r[:,:,:1],-1).mean(1);scale=np.var(r[:,:,0],-1).mean(1)
    for row in table('readout','damage'):
        if row['form']!='both':continue
        w=wts(row);j=order.index(row['arm'])
        eq(row['damage'],(w@mse[:,j])/(w@scale),'damage')
        eq(row['G'],1-(w@mse[:,j])/(w@mse[:,1]),'gain')
    for mode in ['bridge','focus']:
        z=field(mode)['score']
        if mode=='bridge':require(np.array_equal(z[...,0,:],core[...,1,:])and np.array_equal(z[...,8,:],core[...,0,:]),'native')
        else:require(np.array_equal(z[...,8,:],z[:,::-1,:,0,:]),'other context')
        y=z[...,:11].astype(float);gap=y[a]-y[b];err=np.var(gap-gap[...,8:9,:],-1)
        ok=(z[ij,...,0,:]==z[ij,...,1,:]).all((1,2,3,4))
        for row in table('stress','sensitivity'):
            if row['mode']!=mode:continue
            w=wts(row,keep=ok if row['set']=='clean'else None)
            sl=dict(common=slice(0,1),science=slice(1,2),both=slice(0,2))[row['form']]
            cost=w@err[:,:,sl].mean((1,2))
            for j,h in enumerate(['own','weights','value','both','read20','read28','terminal'],1):eq(row[h],1-cost[j]/cost[0],'route')
        for t in table('transfer','behavior'):
            if t['mode']!=mode or t['arm']!='both':continue
            ids=np.flatnonzero([s['part']==t['panel']for s in sub])
            def good(j):
                y0=y[ids,:,:,j];return (y0.argmax(-1)==truth[ids,None,None])&((y0==y0.max(-1,keepdims=True)).sum(-1)==1)
            eq(t['recovered'],(good(8)&~good(0)&good(4)).sum(),'recovered')
    for t in table('stable','results'):
        if int(t['same']):continue
        g=next(v for v in table('identify','retrieval') if v['arm']=='F'and v['panel']==t['panel']and v['method']==t['method']and v['pool']=='mean')
        eq(t['old'],float(g['top']),'stable')
    for t in table('permutation','control'):
        vals=field('permutation','null')[t['panel']+t['method']][int(t['within']!='genus')]
        eq(t['p'],(1+int((vals>=int(t['observed'])).sum()))/(len(vals)+1),'permutation')
    s=field('predict','predictions')
    for t in table('predict','comparison'):
        y=s[t['context']+'Y'];q=s[t['context']+t['rule']]
        def sign(a):
            diff=a[:,0]-a[:,1];return np.where(abs(diff)<1.e-11,0,np.sign(diff))
        eq(t['accuracy'],.5+.5*wts(t)@(sign(y)*sign(q)),'forecast')
    out=dict(phase=4556,parent=PREV,success=success,failed={'calls':sha(fail/'index.json'),'early':sha(first/'index.json')},code={p.name:sha(p)for p in sorted(HERE.glob('p4556_*.py'))},tests=dict(checks),runtime=times,offline=True,archived=False,independentNode=False)
    out['failed']['split']=sha(oldSplit/'index.json')
    counts=early['removed']
    require(np.array_equal(counts[:,0],counts[:,1]+counts[:,2])and np.array_equal(counts[:,0],counts[:,3]+counts[:,4]),'links')
    for j,r in enumerate(doc['rows']):
        count=r['pos'][6]-r['pos'][4]
        eq(counts[j//8,0,j%8],count*(count-1)//2,'edges')
    out['tests']=dict(checks)
    dest=D/'final.json'
    if dest.exists():require(read(dest)==out,'identical')
    else:check_write(D,2**20);save(dest,out)
    print(sum(checks.values()),checks,times,sha(dest))
if __name__=='__main__':run()
