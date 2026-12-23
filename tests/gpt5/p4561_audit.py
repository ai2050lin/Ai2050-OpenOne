"""Same host alternative formulas. Also check response identity, cross-fitting, donors and ledgers."""
from p4561_support import *
def run():
    prev();tags='heads impact identity binding routes context donor support geometry'.split()
    success={k:verify(k)for k in tags};checks=Counter();times={};arms={}
    def eq(a,b,k):
        require(np.allclose(np.asarray(a,float),b,atol=2.e-8,rtol=2.e-8),k+str(a)[:50]+' vs '+str(b)[:50]);checks[k]+=1
    def weights(a,keep):
        counts=Counter(v['genus']for v,z in zip(a,keep)if z)
        if len({v['family'] for v,z in zip(a,keep)if z})<5:return keep/keep.sum()
        return np.array([1/(len(counts)*counts[v['genus']])if z else 0 for v,z in zip(a,keep)])
    for k in tags:
        p=read(D/k/'offline_plan.json');env=p['environment']
        require(p['receipt']is None and p['phase']==4561 and p['offline']and p['supplement']==SUPP and not any(env[j]for j in ['archive','query','weight_change'])and all(success[j]==h for j,h in p['dependencies'].items()),'plan')
        if p['design'].get('cuda'):
            arms[k]=p['design']['arms'];d=D/k/'local';lines=(d/'output.log').read_text('utf8').splitlines()
            require('saving'in lines[-1]and sum(' B'in l for l in lines)==40 and read(d/'runtime.json')['plan']==sha(d.parent/'offline_plan.json'),'log')
            times[k]={key:max(float(z.split(key+'=')[1].split()[0])for z in lines)for key in ['peak_MiB','elapsed_s','shared_MiB']}
            x=field(k);require(all(np.isfinite(x[v]).all()for v in x),'finite')
            if 'replay'in x:require(not x['replay'].any(),'suffix')
    require(sum(z['elapsed_s']for z in times.values())<10800,'budget')
    fail=D/'effects';ix=read(fail/'local/index.json')
    require(ix['state']=='failed' and ix['plan']==sha(fail/'offline_plan.json')and all(sha(HERE/k)==v for k,v in read(fail/'offline_plan.json')['code'].items()),'failed record')
    fail2=D/'focus';require(read(fail2/'local/index.json')['state']=='failed'and all(sha(HERE/k)==v for k,v in read(fail2/'offline_plan.json')['code'].items())and not any(list((r/'local').glob('*.csv'))for r in [fail,fail2]),'failed reports')
    a,rows=inputs();k=kernel();u,v=k['u'],k['v'];g=k['good'];w=k['wrong'];base=baseline()[:,0]
    pair=[a[i]for i in u];unseen=~np.isin(np.arange(334),list(oldpairs()))
    pair_ok=g[u]&g[v];strict=k['strict'];pool=nowcase()[2]['pool']
    species=dict(all=np.ones_like(g),perfect=g,strict=strict,stable=k['stable'],unranked=g&unseen)
    samples=dict(perfect=pair_ok,plain=pair_ok&k['plain'],unranked=pair_ok&unseen[u]&unseen[v],other=~pair_ok,all=np.ones_like(pair_ok))
    require(all(a[i]['family']!=a[j]['family']or k['fold'][i]==k['fold'][j]for i in range(len(a))for j in range(i)),'fold identity')
    f=field('heads');take=p60.field('edge')['take'].flatten();ref=p60.field('edge')['score'].reshape(-1,13,15)
    require(np.array_equal(f['score'][take][:,[1,2]],ref[:,[1,3]]),'old')
    for stage,group in [('heads','impact'),('routes','context'),('donor','support')]:
        data=field(stage);require(np.array_equal(data['score'][:,0],base),'natural')
        score=data['score'].reshape(334,4,len(arms[stage]),15);palette=score[...,:11];out=palette.argmax(-1)
        out[(palette==palette.max(-1,keepdims=True)).sum(-1)>1]=-1
        guess=np.full_like(out,-1)
        for j,ids in enumerate(read(D/stage/'offline_plan.json')['choices']):
            guess[np.isin(score[...,11],ids)&(score[...,13]>score[...,14])]=j
        valid=np.array([b['gold']for b in a])[:,None,None]
        for row in table(group,'behavior'):
            idx=species[row['scope']];y=(out if row['format']=='palette' else guess)[idx]==valid[idx]
            z=y[...,arms[stage].index(row['arm'])]
            eq([row[key]for key in ['correct','all4','lost','gained']],[z.sum(),z.all(1).sum(),(y[...,0]&~z).sum(),(~y[...,0]&z).sum()],'behavior')
    masks=f['cut']
    for j,key in enumerate(arms['heads']):
        for l in [0,2]:
            idx=np.flatnonzero(masks[j,l//2]);active='02'in key or str(l)in key.split('_')[0]
            if key=='F'or not active:choose=set()
            elif key.startswith('off'):choose=set(range(40))
            else:
                h=key.split('_')[-1]
                if h.startswith('H'):choose={int(h[1:])}
                else:choose=set(({0:[14,10],2:[19,16]}if h=='pair'else{0:[18,12],2:[15,28]})[l])
                if key.startswith('save'):choose=set(range(40))-choose
            require(choose==set(idx),'head cut');checks['mask']+=1
    def X(key):return field(key)['score'][...,:11].astype(float).reshape(334,2,2,-1,11)
    def sub(row):
        return dict(both=slice(None),taxon=slice(0,1),alias=slice(1,2))[row['form']]
    raw=X('heads');rt=X('routes')
    for tag,tab,x in [('impact','paths',raw),('context','dose',rt),('context','focus',rt)]:
        for row in table(tag,tab):
            h=row['metric'];unit=h=='H'
            weights0=weights(a if unit else pair,(species if unit else samples)[row['sample']])
            def select(z):
                y=(z if unit else z[u]-z[v])[:,sub(row)]
                return y if h=='D' else np.diff(y,axis=2)
            def loss(z):return weights0@z.var(-1).mean((1,2))
            F=select(raw[...,0,:])
            block=row.get('layer',row.get('block'))
            if tab=='focus':
                z=select(rt[...,arms['routes'].index(row['arm']+block),:])
                eq([row['reverse'],row['projection'],row['remaining']],[1-loss(z+F)/(4*loss(F)),.5+(loss(z-F)-loss(z+F))/(8*loss(F)),loss(z)/loss(F)],tab)
                continue
            base0=loss(select(raw[...,arms['heads'].index('off'+block),:])-F)
            c,t,r,h2=['cut'+block+'_'+row['unit'],'cut'+block+'_ctrl','save'+block+'_'+row['unit'],'save'+block+'_ctrl']if tag=='impact'else['doseCut'+block,'doseCtrl'+block,'doseSave'+block,'doseSaveCtrl'+block]
            def get(k):return loss(select(x[...,arms['heads' if tag=='impact' else 'routes'].index(k),:])-F)/base0
            eq([row[q]for q in ['damage','rescue','overCut','overSave']],[get(c),1-get(r),get(c)-get(t),get(h2)-get(r)],tab)
    truth=field('identity')['hit']
    for row in table('identity','stats'):
        keep=dict(strict=strict,all=pool,unranked=strict&unseen)[row['sample']]
        mat=truth[[8,12,16,20].index(int(row['layer'])),int(row['method']=='raw')].sum((-2,-1))/16
        coef=weights(a,keep)
        j=arms['heads'].index(row['arm'])
        eq([row['hit'],row['loss']],[coef@mat[j],coef@(mat[0]-mat[j])],'identification')
    sets=dict(strict=strict[u]&strict[v],plain=samples['plain'],equal=samples['plain']&np.isin(np.arange(len(u)),p60.field('edge')['use']),perfect=pair_ok)
    margin={key:obj for key,obj in field('binding').items()}
    for row in table('binding','assignment'):
        z=margin['m'+row['layer']][arms['heads'].index(row['arm'])]
        def match(z):return ((z>=1.e-7)+.5*(np.abs(z)<1.e-7)).mean(-1)
        coef=weights(pair,sets[row['sample']])
        eq([row['hit'],row['embedding'],row['margin']],[coef@match(z),coef@match(margin['emb'][0]),coef@z.mean(-1)],'binding')
    dx=field('donor');names=arms['donor'];m=dx['donor'];b=dx['enabled']
    for j,tag in enumerate(names):
        wrong='wrong'in tag;flip=('frame'in tag.lower())+2*int('alt'in tag.lower())
        require(np.array_equal(m[:,j]//4,(w if wrong else np.arange(334)).repeat(4)) and (m[:,j]%4==(np.arange(1336)%4^flip)).all(),'donor')
        require(list(b[:,j])==[j>=2 and '0'in tag,j>=2 and '2'in tag],'enable')
        checks['donor']+=1
    y=X('donor');require(np.array_equal(y[...,:2,:],raw[...,[0,3],:]),'donor control')
    known=g&g[w]&(w!=np.arange(334))
    dmask=dict(known=known,equal=known&k['equal'],strict=known&strict,tiny=known&strict&k['equal'])
    for row in table('support','advantages'):
        data=y[:,sub(row)]
        if row['metric']=='H':data=np.diff(data,axis=2)
        def err(j):
            return weights(a,dmask[row['sample']])@(data[...,j,:]-data[...,0,:]).var(-1).mean((1,2))
        eq([row['gap']],[(err(names.index(row['right']+row['block']))-err(names.index(row['left']+row['block'])))/err(1)],'transfer')
    for row in table('impact','rescue'):
        choices=arms['heads'];tag=row['layer']
        mask=species[row['scope']]
        h=raw[mask];gold=np.array([item['gold'] for item in a])[mask,None,None]
        def hit(key):
            z=h[...,choices.index(key),:]
            return (z.argmax(-1)==gold)&((z==z.max(-1,keepdims=True)).sum(-1)==1)
        clean=hit('F');loss=clean&~hit('off'+tag);save0=hit('save'+tag+'_'+row['unit'])
        eq([row[q]for q in ['damaged','recovered','collateral']],[loss.sum(),(loss&save0).sum(),(clean&~loss&~save0).sum()],'recovery')
    hv=dx['terminal'].transpose(1,0,2,3).reshape(1336,-1).astype(float)
    hv/=np.linalg.norm(hv,axis=1,keepdims=True)
    for row in table('geometry','paths'):
        if row['sample'] not in dmask or row['feature']!='four':continue
        suf={'both':3,'alias':2,'focus':1}[row['test']]
        own=np.arange(1336)^suf;wrong=w.repeat(4)*4+own%4
        similarity=lambda j:1-.5*np.square(hv-hv[j]).sum(-1).reshape(334,4)
        A=similarity(own);B=similarity(wrong);coef=weights(a,dmask[row['sample']])
        match=(A-B>=1.e-11)+.5*(np.abs(A-B)<1.e-11)
        eq([row['own'],row['wrong'],row['hit']],[coef@q.mean(1)for q in [A,B,match]],'geometry')
    if not (D/'bridge/local/index.json').exists():
        print('Partial checks complete. Awaiting the full prefix controls.',sum(checks.values()),flush=True)
        return
    for stage in ['factor','bridge']:
        success[stage]=verify(stage)
        plan=read(D/stage/'offline_plan.json')
        require(plan['receipt']is None and plan['phase']==4561 and not any(plan['environment'][f] for f in ['archive','query','weight_change']) and all(success[j]==h for j,h in plan['dependencies'].items()),'links')
    dr=D/'factor/local';lines=(dr/'output.log').read_text('utf8').splitlines()
    require('saving'in lines[-1]and sum(' B'in l for l in lines)==40 and read(dr/'runtime.json')['plan']==sha(dr.parent/'offline_plan.json'),'log')
    times['factor']={key:max(float(z.split(key+'=')[1].split()[0])for z in lines)for key in ['peak_MiB','elapsed_s','shared_MiB']}
    require(sum(z['elapsed_s']for z in times.values())<10800,'total time')
    z=field('factor');require(not z['opposite'].any()and not z['replay'].any()and np.array_equal(z['score'][:,0],baseline()[:,0])and np.array_equal(z['score'][:,3],baseline()[np.arange(1336)^1,0]),'full prefix')
    arm=read(D/'factor/offline_plan.json')['design']['arms']
    mat=X('factor')
    for row in table('bridge','paths'):
        single=row['metric']=='H'
        coef=weights(a if single else pair,(species if single else samples)[row['sample']])
        m=(mat if single else mat[u]-mat[v])[:,sub(row)]
        z=m[...,0,:];test=m[...,arm.index(row['arm']),:];dst=z[:,:,::-1]
        def cost(y):return coef@y.var(-1).mean((1,2))
        den=cost(dst-z);G=1-cost(test-dst)/den;C=cost(test-z)/den
        eq([row['G'],row['C'],row['B']],[G,C,(G+C)*.5],'prefix')
    out=dict(phase=4561,parent=PREV,supplement=SUPP,success=success,failed=dict(effects=sha(fail/'local/index.json'),focus=sha(fail2/'local/index.json')),code={p.name:sha(p)for p in sorted(HERE.glob('p4561_*.py'))},tests=dict(checks),runtime=times,offline=True,archived=False,independentNode=False)
    dest=D/'final.json'
    if dest.exists():require(read(dest)==out,'identical')
    else:check_write(D,2**20);save(dest,out)
    print(sum(checks.values()),checks,times,sha(dest))
if __name__=='__main__':run()
