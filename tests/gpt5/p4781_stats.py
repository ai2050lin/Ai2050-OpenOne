"""P4781. Sentence-level estimands, no selection of new heads or thresholds."""
from p4781_audit import *
from functools import lru_cache
@lru_cache(None)
def boot(n):return np.random.default_rng(4781).multinomial(n,np.full(n,1/n),5000)/n
def ci(y,i,family=1):
    bins,q=np.unique(slot[i],return_inverse=True)
    if not len(i):return [None]*3
    v=np.bincount(q,weights=y[i])/np.bincount(q)
    return [float(v.mean()),*np.percentile(boot(len(v))@v,[2.5/family,100-2.5/family]).tolist()]
def table(file,ar):
    with (release/file).open('w',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(ar[0]));w.writeheader();w.writerows(ar)
from itertools import permutations
f=2*(2*rank['H']-1)
def join(k,axis=0):return np.concatenate([p[k]for p in files],axis=axis)
def load():
    global files,valid,opt,ids,logits,m,E,hit,U,G,z,Z,mass,proj,qual,mix,phase
    files=[np.load(part(i))for i in range(0,N,256)]
    valid=~np.isin(slot,read(R/'audit.json')['excluded'])
    ids=join('ids');opt=join('option').astype(float);logits=join('logits')
    m=opt[a,:,idx]-opt[a,:,idx^1];E=abs(m-m[:,0,None]);hit=ids[:,:,0]==tokens[idx,None]
    U,G,z,Z=[join(k,1).T.astype(float)for k in ['up','gate','before','applied']]
    mass,proj=[{h:join(k+h,1).T.astype(float)for h in heads}for k in ['mass','axis']]
    phase={h:join('act'+h,1).swapaxes(0,1) for h in heads}
    mix=join('share',1).T
    qual=[]
    for st in styles:
        for k in range(4 if st=='full'else 2):
            x=a[valid&(style==st)&(a%2==0)&(a%(8 if st=='full'else 4)==2*k)]
            v=dict(style=st,H=rows[x[0]]['H'],F=rows[x[0]]['F'])
            for label,sub in [('all',valid),('letter',mode==0),('role',mode==1)]:
                q=x[sub[x]];w=int((hit[q,0]&hit[q^1,0]).sum())
                v[label]=dict(n=len(q),ok=w,passed=w>len(q)/2)
            qual.append(v)
def shap(y):
    matrix=y[:,2:18];v=np.zeros((N,4))
    for perm in permutations(range(4)):
        mask=0
        for h in perm:
            nxt=mask|(1<<h)
            v[:,h]+=f*(matrix[:,mask]-matrix[:,nxt])/48
            mask=nxt
    delta(v.sum(1),f*(matrix[:,0]-matrix[:,-1])/2,1e-7)
    return v
def summary(st,i,sub):
    eligible=all(r[sub]['passed']for r in qual if r['style']==st)
    metrics={};a0=hit[:,0]
    for k,t in enumerate(arms):
        metrics[t]=dict(n=len(i),ok=int(hit[i,k].sum()),m=ci(m[:,k],i),err=ci(E[:,k],i),up=ci(f*U[:,k],i),
            diff=ci(m[:,k]-m[:,0],i),move=ci(f*(U[:,0]-U[:,k])/2,i),changed=int((ids[i,0,0]!=ids[i,k,0]).sum()))
    attr={}
    for name,y in [('up',U),('margin',m),('product',Z),('projection',phase['8']@vec['8'])]:
        b=shap(y)
        attr[name]={}
        for l,key in enumerate('QKVC'):
            attr[name][key]=dict(amount=ci(b[:,l],i,4),vs={k:ci(b[:,l]-b[:,h],i,4)for h,k in enumerate('QKVC')if l!=h})
    eq=ci(f*(U[:,j('rotH')]-U[:,j('h15')])/2,i)
    safety=ci(m[:,j('rotOff')]-m[:,j('off')],i)
    check=eligible and metrics['clean']['up'][1]>0 and metrics['off']['diff'][2]<0 and metrics['off']['ok']<metrics['clean']['ok'] and safety[1]>0
    winner=[h for h,r in attr['up'].items()if r['amount'][1]>0 and min(v[1]for v in r['vs'].values())>0]
    dual={}
    for h in ['24','27','both']:
        b=j('off');c=j('cut'+h);d=j('drop'+h);l=j('lock'+h);r=j('rotDemo'+h)
        adapt=ci(m[:,b]-m[:,l],i)
        add=ci((m[:,b]-m[:,c])-(m[:,0]-m[:,d]),i)
        diff=ci(m[:,r]-m[:,c],i)
        ok=lambda t:int(hit[i,t].sum())
        dual[h]=dict(benefit=ci(m[:,b]-m[:,c],i),intact=ci(m[:,0]-m[:,d],i),interaction=add,adaptive=adapt,
           adaptiveUp=ci(f*(U[:,b]-U[:,l]),i),vsRotate=diff,netInteraction=(ok(b)-ok(c))-(ok(0)-ok(d)),netAdaptive=ok(b)-ok(l),
           compensation=bool(check and st in ('full','guided') and min(adapt[1],add[1])>0 and ok(b)>ok(l) and ok(b)-ok(c)>ok(0)-ok(d)))
    benefit={k:ci(E[:,j(k)]-E[:,j('fix')],i)for k in ['off','opposite','peer']}
    net=metrics['fix']['ok']-metrics['off']['ok']
    return dict(eligible=eligible,first=int((ids[i,0,0]==tokens[idx[i]^rank['H'][i]]).sum()),metrics=metrics,shap=attr,eq=eq,safety=safety,
        joint=dual,nonadd=ci(m[:,b]-m[:,j('cut24')]-m[:,j('cut27')]+m[:,j('cutboth')],i),
        check=bool(check),lead=winner if check and eq[1]>0 else [],gain=benefit,net=net,rescue=bool(check and net>0 and min(v[1]for v in benefit.values())>0))
def main():
    global vec
    vec=basis();load();check_write(R,2<<30);release.mkdir(exist_ok=True)
    print('both correct',[(q['style'],q['all']['ok'],q['letter']['ok'],q['role']['ok'])for q in qual])
    groups={};atlas=[];channels=[];slope=[];counter={}
    for st in styles:
        i=a[valid&(style==st)]
        g=groups[st]={k:summary(st,i[sub[i]],k)for k,sub in [('all',valid),('letter',mode==0),('role',mode==1)]}
        q=g['all'];b=j('off');c=j('fix')
        counter[st]={k:i[sub[i]].tolist()for k,sub in [('returned',~hit[:,b]&hit[:,c]),('regressed',hit[:,b]&~hit[:,c]),('lost',hit[:,0]&~hit[:,b]),('wrongNatural',~hit[:,0])]}
        for t,k in enumerate(arms):
            r=q['metrics'][k]
            atlas.append(dict(style=st,eligible=q['eligible'],arm=k,n=r['n'],ok=r['ok'],margin=r['m'][0],error=r['err'][0],deltaUp=r['up'][0],lo=r['up'][1],hi=r['up'][2],transfer=r['move'][0]))
            for h in heads:
                if h!='8'and st in ('direct','bare'):continue
                channels.append(dict(style=st,arm=k,head=h,source='cue'if h=='8'else'demoAnswers',
                    naturalSourceMass=mass[h][i,t].mean(),sourceProjection=proj[h][i,t].mean(),
                    deltaSource=(f[i]*proj[h][i,t]).mean(),deltaAct=(f[i]*(phase[h][i,t]@vec[h])).mean(),
                    deltaFinal=ci(f*U[:,t],i)[0]))
        for k,p in q['shap'].items():
            for h,x in p.items():
                slope.append(dict(style=st,metric=k,component=h,estimate=x['amount'][0],lo=x['amount'][1],hi=x['amount'][2]))
    write(R/'conclusion.json',dict(run=run,qualified=qual,groups=groups,n=int(valid.sum())))
    table('interventions.csv',atlas);table('paths.csv',channels);table('attribution.csv',slope)
    with (R/'case_results.jsonl').open('w',encoding='utf8')as file:
        for i,row in enumerate(rows):
            r=dict(row,run=run,valid=bool(valid[i]),position=len(doc['seq'][i])-1,input_ids=doc['seq'][i],regions=doc['reg'][i],
               arms=arms,words=words,top3=ids[i].tolist(),logits=logits[i].tolist(),options=opt[i].tolist(),m=m[i].tolist(),
               correct=hit[i].tolist(),gate=G[i].tolist(),up=U[i].tolist(),applied=Z[i].tolist(),before=z[i].tolist(),
               mixedShare=mix[i].tolist(),mass={h:v[i].tolist()for h,v in mass.items()},project={h:v[i].tolist()for h,v in proj.items()})
            file.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    write(release/'llama.json',dict(run=run,model=doc['model'],parent=dict(path='../p4780/llama.json',sha=sha(base/'p4780/llama.json')),
        evidence={k:sha(R/k) for k in ['verified.json','seal.json','audit.json','main/done.json','main/arms.json','case_results.jsonl','conclusion.json']},
        nodes=['B15/H8','B17/H24','B17/H27','B18/10857'],peer=2496,
        boundary='last colon, first output, zero-based. Pre-O head components, pre-Down product',
        cases=counter,results={st:dict(qualified=q['all']['eligible'],dominant=q['all']['lead'],joint=q['all']['joint']['both']['compensation']if st in ['full','guided']else None,cell=q['all']['rescue'])for st,q in groups.items()}))
    print(run,len(rows),len(arms),len(channels))
if __name__=='__main__':main()
