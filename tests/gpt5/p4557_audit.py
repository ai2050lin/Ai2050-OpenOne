"""Same-machine independent reductions on stored fields. Not an independent model run."""
from p4557_base import *
def run():
    prev()
    tags='border bracket anchors gates gatecheck units focus routecheck rolling recovery same qdose qcheck'.split()
    success={k:verify(k)for k in tags};checks=Counter();times={}
    def eq(a,b,k):
        require(np.allclose(np.asarray(a,float),b,atol=1e-8,rtol=2e-8),k+str(a)[:55]+' vs '+str(b)[:55]);checks[k]+=1
    fail=D/'cascade'/'local';ix=read(fail/'index.json');fp=read(fail.parent/'offline_plan.json')
    require(ix['state']=='failed'and 'same local scores'in ix['error']and ix['files']==files(fail)and
        ix['plan']==sha(fail.parent/'offline_plan.json')and all(sha(HERE/k)==v for k,v in fp['code'].items())and
        sha(fail/'index.json')==read(D/'rolling/offline_plan.json')['design']['failed'],'failed trace')
    fail2=D/'feedback'/'local';ix2=read(fail2/'index.json')
    require(ix2['state']=='failed'and 'same length'in ix2['error']and ix2['files']==files(fail2)and
        ix2['plan']==sha(fail2.parent/'offline_plan.json')and sha(fail2/'index.json')=='2e51b8f037eed1bbffa6345fa4f4f6a713d153c2e06ddce71e0644a9cd08c361','feedback')
    fail3=D/'carry'/'local';ix3=read(fail3/'index.json')
    require(ix3['state']=='failed'and 'same shape'in ix3['error']and ix3['files']==files(fail3)and
        ix3['plan']==sha(fail3.parent/'offline_plan.json')and sha(fail3/'index.json')=='f4185d51a92ab83046055bd7882903d02494de79d104c9594935d85a65cf13e8','carry')
    for k in tags+['cascade','feedback','carry']:
        p=read(D/k/'offline_plan.json');env=p['environment']
        require(p['receipt']is None and p['phase']==4557 and p['offline']and not any(env[j]for j in ['archive','query','weight_change'])and all(success[j]==h for j,h in p['dependencies'].items()),'plan')
        if p['design'].get('cuda'):
            d=D/k/'local';lines=(d/'output.log').read_text('utf8').splitlines()
            require('saving'in lines[-1]and sum(' B'in l for l in lines)==(16 if k=='border'else 40)and read(d/'runtime.json')['plan']==sha(d.parent/'offline_plan.json'),'log')
            times[k]={key:max(float(z.split(key+'=')[1].split()[0])for z in lines)for key in ['peak_MiB','elapsed_s','shared_MiB']}
            x=field(k);require(all(np.isfinite(x[v]).all()for v in x),'finite')
            if 'replay'in x:require(not x['replay'].any(),'suffix')
    m=doc();sub=m['subjects'];pairs=m['pairs'];ij=np.array([v['ids']for v in pairs]);a,b=ij.T
    def wts(tag,entries=pairs,keep=None,even=False):
        ids=np.array([v['part']==tag['panel']and(tag['kind']=='all'or v['same']==(tag['kind']=='same'))for v in entries])
        if keep is not None:ids&=keep
        if int(tag['families'])<4 and not even:return ids/ids.sum()
        counts=Counter(r['genus']for r,z in zip(entries,ids)if z)
        return np.array([1/(len(counts)*counts[r['genus']])if z else 0 for r,z in zip(entries,ids)])
    def rate(x):return np.where(abs(x)<1e-11,.5,x>0).mean(-1)
    bd=field('border');elig=(bd['boundary'].reshape(-1,4)[ij]>0).all((1,2))
    eq([elig[:289].sum(),elig[289:].sum()],[161,34],'bracketN')
    for v in table('bracket','contrast'):
        i=1+3*['cut','mass','size'].index(v['mode'])
        w=wts(v,keep=elig if v['subset']=='both'else None)
        l,c,r=rate(bd['sim'][i:i+3])@w;eq(v['adv'],c-.5*(l+r),'bracket')
    chk=field('anchors','reference');small=[sub[h]for h in chk['subjects']]
    ext={}
    for v in table('anchors','comparison'):
        i=['emb','native','cut','first8','focus'].index(v['arm'])
        scores=chk['scores'][:,i,:,0]
        eq([v['direct'],v['pool'],v['outside']],wts(v,small)@scores,'anchors')
        if v['panel']=='ext':ext[v['arm']]=(wts(v,small,even=True)@scores).tolist()
    same=field('same','matched')
    for r in table('same','results'):
        h=int(r['screen']=='sameDisjoint');num=same['counts'][h]
        j=['emb','F','focus','C','actual','local','roll256','active256'].index(r['arm'])
        w=wts(r,sub,num>0)
        eq([r['direct'],r['outside'],r['all4']],w@same['values'][h,:,j],'quartets')
        eq(r['quartets'],num[w>0].sum()/4,'count')
    base=field('gates')['score']
    require(np.array_equal(base[...,:2,:],p56.field('internal')['score'][...,[0,5],:]),'F C')
    require(np.array_equal(base[...,4,:],field('rolling')['score'][...,0,:]),'rolling')
    forms={'common':[0],'scientific':[1],'both':[0,1]}
    for tag,stage in [('gates','gatecheck'),('rolling','recovery'),('focus','routecheck'),('qdose','qcheck')]:
        arr=field(tag);arm=read(D/tag/'offline_plan.json')['design']['arms']
        data=arr['score'][...,:11].astype(float)
        for r in table(stage,'behavior'):
            rows=np.array([i for i,t in enumerate(sub)if t['part']==r['panel']])
            gold=np.array([sub[k]['gold']for k in rows])
            z=data[rows,...,arm.index(r['arm']),:]
            ok=(z==z.max(-1,keepdims=True))
            eq(r['correct'],((ok.sum(-1)==1)&(ok.argmax(-1)==gold[:,None,None])).sum(),'truth')
        delta=data[a]-data[b]
        if tag in ['gates','rolling']:
            g=base[...,:2,:11].astype(float);f,c=(g[a]-g[b]).mean(1).transpose(2,0,1,3)
            z=delta.mean(1)
            sign=rate(arr['sim'])
            for r in table(stage,'contrast'):
                w=wts(r);i=arm.index(r['arm']);sl=forms[r['form']]
                def cost(x):return w@np.var((x-f)[:,sl],axis=-1).mean(1)
                eq(r['G'],1-cost(z[:,:,i])/cost(c),'restore')
                eq(r['match'],sign[i]@w,'match')
        else:
            ref=p56.field('focus')['score']
            require(np.array_equal(arr['score'][...,:2,:],ref[...,[0,2],:]),'F A')
            bad=(ref[...,0,:]!=ref[...,1,:]).any((1,2,3))
            common=.5*(data[a]+data[b])
            for r in table(stage,'contrast'):
                w=wts(r,keep=None if r['rows']=='all'else ~(bad[a]|bad[b]))
                sl=forms[r['form']];h=delta if r['metric']=='contrast'else common
                for key,y in [('Aonly',h[:,:,:,1]),('full',h[:,::-1,:,0])]:
                    def cost(i):return w@np.var((h[:,:,:,i]-y)[:,:,sl],axis=-1).mean((1,2))
                    eq(r[key],1-cost(arm.index(r['arm']))/cost(0),key)
                    if r['arm']=='Q':eq(r['Aqk'if key=='Aonly'else 'Fqk'],(cost(3)-cost(2))/cost(0),'QK')
    doses=field('qdose')['matched']
    require(np.allclose(doses[...,2::2],doses[...,3::2],rtol=2.e-5,atol=1.e-7),'dose')
    out=dict(phase=4557,parent=PREV,success=success,code={p.name:sha(p)for p in sorted(HERE.glob('p4557_*.py'))},tests=dict(checks),runtime=times,anchorsExtEqualGenus=ext,offline=True,archived=False,independentNode=False)
    out['failed']={'cascade':sha(fail/'index.json'),'feedback':sha(fail2/'index.json'),'carry':sha(fail3/'index.json')}
    dest=D/'final.json'
    if dest.exists():require(read(dest)==out,'identical')
    else:check_write(D,2**20);save(dest,out)
    print(sum(checks.values()),checks,times,sha(dest))
if __name__=='__main__':run()
