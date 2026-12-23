"""Same host alternative formulas. Also check response identity, cross-fitting, donors and ledgers."""
from p4560_base import *
def run():
    prev();tags='early kernel measure late transfer units selection edge edgecheck retrieve expand'.split()
    success={k:verify(k)for k in tags};checks=Counter();times={};arms={}
    def eq(a,b,k):
        require(np.allclose(np.asarray(a,float),b,atol=2.e-8,rtol=2.e-8),k+str(a)[:50]+' vs '+str(b)[:50]);checks[k]+=1
    def weights(a,keep):
        counts=Counter(v['genus']for v,z in zip(a,keep)if z)
        if len({v['family'] for v,z in zip(a,keep)if z})<5:return keep/keep.sum()
        return np.array([1/(len(counts)*counts[v['genus']])if z else 0 for v,z in zip(a,keep)])
    for k in tags:
        p=read(D/k/'offline_plan.json');env=p['environment']
        require(p['receipt']is None and p['phase']==4560 and p['offline']and p['supplement']==SUPP and not any(env[j]for j in ['archive','query','weight_change'])and all(success[j]==h for j,h in p['dependencies'].items()),'plan')
        if p['design'].get('cuda'):
            arms[k]=p['design']['arms'];d=D/k/'local';lines=(d/'output.log').read_text('utf8').splitlines()
            require('saving'in lines[-1]and sum(' B'in l for l in lines)==dict(early=40,late=20,units=32,edge=40)[k] and read(d/'runtime.json')['plan']==sha(d.parent/'offline_plan.json'),'log')
            times[k]={key:max(float(z.split(key+'=')[1].split()[0])for z in lines)for key in ['peak_MiB','elapsed_s','shared_MiB']}
            x=field(k);require(all(np.isfinite(x[v]).all()for v in x),'finite')
            if 'replay'in x:require(not x['replay'].any(),'suffix')
    require(sum(z['elapsed_s']for z in times.values())<10800,'budget')
    a,r,ix=bank();kernel=field('kernel');u,v=kernel['u'],kernel['v']
    g=kernel['good'];w=kernel['wrong'];controls=kernel['ok'];e=kernel['equal'];fold=kernel['fold']
    require(np.array_equal(np.sort(w),np.arange(334)),'wrong bijective')
    for j,h in enumerate(a):
        require(h['genus']==a[w[j]]['genus']and h['gold']==a[w[j]]['gold'],'wrong')
        require(all(fold[j]==fold[i]for i,s in enumerate(a)if s['family']==h['family']),'fold')
    same=fold[:,None]==fold[None,:]
    for weight in [kernel['w'],field('late')['weights']]:
        require(not weight[...,same].any()and np.allclose(weight.sum(-1),1,rtol=1.e-5),'held')
    native=baseline()
    require(np.array_equal(native,field('early')['score'][:,:2])and np.array_equal(native,field('late')['reference'])and np.array_equal(native,field('units')['score'][:,:,0]),'replay')
    require(np.array_equal(native[:,[1,1]],field('late')['score'][:,[0,8]]),'native E')
    dose=field('late')['dose'];require(np.allclose(dose,dose[...,:1],rtol=1.e-5,atol=4.e-6),'dose')
    orig=native[...,:11].astype(float).reshape(334,2,2,2,11)
    q=field('units')
    require(np.array_equal(q['ids'][:,:,0],q['ids'][:,np.arange(1336)^2,1]),'slot alt')
    require(np.array_equal(q['ids'][:,:,0],q['ids'][:,np.arange(1336)^1,3]),'slot focus')
    require(np.array_equal(q['ids'][:,: ,2],q['ids'][:,(w[:,None]*4+(np.arange(4)^2)).ravel(),0]),'slot bad')
    def sl(row):return {'both':[0,1],'taxon':[0],'alias':[1]}[row['form']]
    def readout(x,ref,key,path,labels):
        X=x[...,:11].astype(float).reshape(334,2,2,len(labels),11)
        for row in table(key,path+'paths'):
            if row['metric']!='contrast':continue
            b=g[u]&g[v];mask=dict(all=np.ones(len(u),bool),perfect=b,clean=b&kernel['plain'],equal=b&e[u]&e[v],
                bothKnown=b&g[w[u]]&g[w[v]],other=~b)[row['sample']]
            m=weights([a[j]for j in u],mask)
            def cost(x):
                y=x[u][:,sl(row)]-x[v][:,sl(row)]
                if row['mode']=='focus':y=np.diff(y,axis=2)
                return m@y.var(-1).mean((1,2))
            target=orig[...,1-ref,:]
            eq(row['G'],1-cost(X[...,labels.index(row['arm']),:]-target)/cost(orig[...,ref,:]-target),key+path+'G')
        status=X.argmax(-1);status[(X==X.max(-1,keepdims=True)).sum(-1)>1]=-1
        gold=np.array([h['gold']for h in a])
        for row in table(key,path+'behavior'):
            if row['score']!='palette':continue
            keep=dict(all=np.ones(len(g),bool),perfect=g,controls=controls,bothKnown=controls&g&g[w],stable=kernel['stable'])[row['sample']]
            hit=status[keep,...,labels.index(row['arm'])]==gold[keep,None,None]
            eq([row['correct'],row['all4']],[hit.sum(),hit.all((1,2)).sum()],'behavior')
    readout(field('early')['score'],1,'measure','',arms['early'])
    arms['late'][8]='Ereplay'
    readout(field('late')['score'],1,'transfer','',arms['late'])
    for j,t in enumerate(['down_','up_']):readout(q['score'][:,j],j,'selection',t,arms['units'])
    d=field('edge');x=d['score'][...,:11].astype(float)
    left,right=u[d['use']],v[d['use']]
    require(np.array_equal(native[d['take'].ravel(),0],d['score'][...,0,:].reshape(-1,15))and (g[left]&g[right]).all(),'edge')
    require(np.max(d['energy'][0,...,3:6])==0,'null')
    base=orig[np.stack([left,right],axis=1),:,:,1,:]
    for row in table('edgecheck','paths'):
        m=weights([a[j]for j in left],kernel['plain'][d['use']]if row['sample']=='clean'else np.ones(len(left),bool))
        def cost(z):
            t=z[:,:,sl(row)]
            if row['kind']!='context':t=np.diff(t,axis=1)
            if row['kind']!='peer':t=np.diff(t,axis=3)
            return m@t.var(-1).mean((1,2,3))
        f=x[...,0,:];y=x[...,arms['edge'].index(row['arm']),:]
        eq([row['G'],row['flip']],[1-cost(y-f)/cost(base-f),1-cost(y+f)/(4*cost(f))],'edge')
    ret=field('retrieve');mask=nowcase()[2]['pool']
    for row in table('retrieve','summary'):
        select=dict(all=mask,known=g&mask,strict=kernel['strict'])[row['sample']]
        tag='_'.join(row[h]for h in ['layer','space','method'])
        eq(row['hit'],weights(a,select)@ret[tag].mean(1),'retrieval')
    ext=field('expand')
    for row in table('expand','summary'):
        on=kernel['strict']if row['sample']=='strict'else mask
        eq(row['F'],weights(a,on)@ext['F'+row['layer']].sum((1,2))/16,'twopool')
    out=dict(phase=4560,parent=PREV,supplement=SUPP,success=success,code={p.name:sha(p)for p in sorted(HERE.glob('p4560_*.py'))},tests=dict(checks),runtime=times,offline=True,archived=False,independentNode=False)
    dest=D/'final.json'
    if dest.exists():require(read(dest)==out,'identical')
    else:check_write(D,2**20);save(dest,out)
    print(sum(checks.values()),checks,times,sha(dest))
if __name__=='__main__':run()
