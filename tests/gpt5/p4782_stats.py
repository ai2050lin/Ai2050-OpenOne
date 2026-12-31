"""P4782. Sentence-level estimands, no selection of new heads or thresholds."""
from p4782_audit import *
from functools import lru_cache
@lru_cache(None)
def boot(n):return np.random.default_rng(4782).multinomial(n,np.full(n,1/n),5000)/n
def ci(y,i,family=1):
    bins,q=np.unique(slot[i],return_inverse=True)
    if not len(i):return [None]*3
    v=np.bincount(q,weights=y[i])/np.bincount(q)
    return [float(v.mean()),*np.percentile(boot(len(v))@v,[2.5/family,100-2.5/family]).tolist()]
def table(file,ar):
    with (release/file).open('w',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(ar[0]));w.writeheader();w.writerows(ar)
def join(k,axis=0):return np.concatenate([p[k]for p in files],axis=axis)
def load():
    global files,valid,opt,ids,logits,m,sem,case,main,hit,meaning,U,G,z,Z,mass,proj,act,prob,qual,lse
    files=[np.load(part(i))for i in range(0,N,256)]
    valid=~np.isin(slot,read(R/'audit.json')['excluded'])
    ids=join('ids');opt=join('option').astype(float);logits=join('logits');lse=join('lse').astype(float)
    m=opt[a,:,idx]-opt[a,:,idx^1]
    levels=np.logaddexp(opt[:,:,:2],opt[:,:,2:4])
    prob=np.exp(levels-lse[:,:,None])
    sem=levels[a,:,topic]-levels[a,:,topic^1]
    case=opt[a,:,idx]-opt[a,:,idx^2]
    main=np.where((fmt<2)[:,None],case,m)
    hit=ids[:,:,0]==tokens[idx,None]
    meaning=(ids[:,:,0]==tokens[topic,None])|(ids[:,:,0]==tokens[topic+2,None])
    U,G,z,Z=[join(k,1).T.astype(float)for k in ['up','gate','before','applied']]
    mass,proj=[{h:join(k+h,1).T.astype(float)for h in heads}for k in ['mass','axis']]
    vec=basis()
    act={h:join('act'+h,1).swapaxes(0,1)@vec[h] for h in heads}
    qual=[]
    for guided in [1,0]:
        for u in range(4):
            for md in (0,1):
                i=a[valid&(examples==guided)&(fmt==u)&(mode==md)]
                w=i[::2];n=len(w)
                ok=int((hit[w,0]&hit[w^1,0]).sum())
                both=int((meaning[w,0]&meaning[w^1,0]).sum())if u<2 else None
                qual.append(dict(guided=guided,form=forms[u],mode=md,pairs=n,strictBoth=ok,semanticBoth=both,eligible=ok>n/2,
                    strict=int(hit[i,0].sum()),semantic=int(meaning[i,0].sum())if u<2 else None))
def summarize(i,isword,eligible):
    primary=main;target=sem if isword else m
    scores={}
    for k,b in enumerate(arms):
        scores[b]=dict(ok=int(hit[i,k].sum()),semantic=int(meaning[i,k].sum())if isword else None,
            avg=ci(primary[:,k],i),correctMargin=ci(m[:,k],i),topicMargin=ci(sem[:,k],i)if isword else None,
            prob=ci(prob[a,:,topic][:,k],i)if isword else None,opposing=ci(prob[a,:,topic^1][:,k],i)if isword else None,
            change=ci(primary[:,k]-primary[:,0],i),absUp=ci(abs(U[:,k]-U[:,0]),i),
            changed=int((ids[i,k,0]!=ids[i,0,0]).sum()))
    effects={}
    for op,y,pred in [('topic',target,meaning if isword else hit),('rule',primary,hit),('off',primary,hit)]:
        k=j(op);r=j(op+'Rot');e=ci(y[:,r]-y[:,k],i)
        loss=ci(y[:,0]-y[:,k],i)
        effects[op]=dict(loss=loss,over=e,net=int(pred[i,k].sum())-int(pred[i,0].sum()),
            passed=bool(eligible and min(e[1],loss[1])>0 and pred[i,k].sum()<pred[i,0].sum()))
    res={}
    for op,controls in [('lockpair',['off','wrongpair','otherRulepair','dynRotpair']),('fix',['off','peer','opposite'])]:
        k=j(op);b=j('off');v={c:ci(primary[:,k]-primary[:,j(c)],i)for c in controls}
        net=int(hit[i,k].sum())-int(hit[i,b].sum())
        res[op]=dict(vs=v,net=net,passTest=bool(eligible and effects['off']['passed']and net>0 and min(x[1] for x in v.values())>0),
            recovered=i[hit[i,0]&~hit[i,b]&hit[i,k]].tolist(),lost=i[hit[i,0]&hit[i,b]&~hit[i,k]].tolist(),
            semLost=i[meaning[i,0]&~meaning[i,k]].tolist()if isword else None)
    extra={name:ci(primary[:,j(x)]-primary[:,j(y)],i)for name,x,y in [('sameVsCross','sameOutputpair','crosspair'),
            ('lockVsWrong','lockpair','wrongpair'),('24vs27','cross24','cross27')]}
    return dict(n=len(i),eligible=eligible,scores=scores,effects=effects,rescue=res,extra=extra)
def mainrun():
    load();check_write(R,2<<30);release.mkdir(exist_ok=True)
    print('qualification',[(r['strictBoth'],r['semanticBoth'])for r in qual])
    g={};ledger={};tally=[];path=[]
    for has in [1,0]:
        for k,group in [('word',[0,1]),('code',[2,3])]+[(name,[n])for n,name in enumerate(forms)]:
            label=('demo_'if has else 'bare_')+k;i=a[valid&(examples==has)&np.isin(fmt,group)]
            eligible=all(r['eligible']for r in qual if r['guided']==has and forms.index(r['form'])in group)
            u=g[label]=summarize(i,group[0]<2,eligible)
            if not has:u['rescue'].pop('lockpair')
            ledger[label]=dict(eligible=eligible,n=len(i),H8=u['effects'],rescue=u['rescue'],wrong=i[~hit[i,0]].tolist())
            for b,x in u['scores'].items():
                if not has and j(b)>=j('erase24'):continue
                tally.append(dict(group=label,eligible=eligible,arm=b,n=len(i),strict=x['ok'],semantic=x['semantic'],
                  ruleMargin=x['avg'][0],delta=x['change'][0],lo=x['change'][1],hi=x['change'][2],sameForm=x['correctMargin'][0],
                  topicMargin=x['topicMargin'][0]if x['topicMargin']else None,targetProb=x['prob'][0]if x['prob']else None,
                  opposingProb=x['opposing'][0]if x['opposing']else None,absUp=x['absUp'][0]))
                for h in heads:
                    if not has and h!='8':continue
                    t=j(b)
                    path.append(dict(group=label,arm=b,head=h,mass=mass[h][i,t].mean(),sourcePre=proj[h][i,t].mean(),
                        applied=act[h][i,t].mean(),move=abs(act[h][i,t]-act[h][i,0]).mean(),
                        dUp=abs(U[i,t]-U[i,0]).mean(),appliedProduct=Z[i,t].mean()))
    table('qualification.csv',qual);table('behavior.csv',tally);table('paths.csv',path)
    write(R/'conclusion.json',dict(run=run,qualified=qual,groups=g,usable=int(valid.sum())))
    with (R/'case_results.jsonl').open('w',encoding='utf8')as file:
        for i,row in enumerate(rows):
            r=dict(row,run=run,valid=bool(valid[i]),position=len(doc['seq'][i])-1,input_ids=doc['seq'][i],regions=doc['reg'][i],
               arms=arms,words=words,top3=ids[i].tolist(),logits=logits[i].tolist(),options=opt[i].tolist(),m=m[i].tolist(),
               correct=hit[i].tolist(),gate=G[i].tolist(),up=U[i].tolist(),applied=Z[i].tolist(),before=z[i].tolist(),
               ruleMargin=main[i].tolist(),sem=sem[i].tolist(),prob=prob[i].tolist(),lse=lse[i].tolist(),
               mass={h:v[i].tolist()for h,v in mass.items()},project={h:v[i].tolist()for h,v in proj.items()})
            file.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    write(release/'llama.json',dict(run=run,model=doc['model'],parent=dict(path='../p4781/llama.json',sha=sha(base/'p4781/llama.json')),
        evidence={k:sha(R/k)for k in ['verified.json','seal.json','audit.json','main/done.json','main/arms.json','case_results.jsonl','conclusion.json']},
        nodes=['B15/H8','B17/H24','B17/H27','B18/10857'],peer=2496,
        boundary='last colon, first output, zero-based. Pre-O head components, pre-Down product',ledger=ledger))
    print(run,len(tally),len(path))
if __name__=='__main__':mainrun()
