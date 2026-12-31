"""Behavioral factorials and causal outcomes on prequalified blocks, clustered by frame."""
from p4784_audit import *
@lru_cache(None)
def boot(n):
    return np.random.default_rng(4784).multinomial(n,np.full(n,1/n),5000)/n
def ci(z,s):
    keys,r=np.unique(s,return_inverse=True)
    if not len(keys):return [None]*3
    y=np.bincount(r,weights=z)/np.bincount(r)
    return [float(y.mean()),*np.percentile(boot(len(keys))@y,[2.5,97.5]).tolist()]
def behavior(data):
    top=data['ids'][:,0];ok=top==tok[idx];rival=top==tok[idx^1]
    v=data['option'];m=(v[a,idx]-v[a,idx^1]).astype(float)
    tt=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    orders=[];strata=[];paired=[];errors=[]
    for label,mask in [('word',policy==0),('code',policy>0)]:
        for width in (0,1):
            view=(dual==width)&mask&(examples==1)
            for name,sub in [('all',examples==1),('letter',mode==0),('role',mode==1),('alt',pat==0),('mixed',pat==1)]+[(topics[2*g],group==g)for g in range(4)]:
                i=a[view&sub];w=i[::2];r=i[policy[i]==1]
                both=(ok[w]&ok[w^1]);code=label=='code'
                strata.append(dict(kind=label,dual=width,group=name,n=len(i),frames=len(set(slot[i])),ok=int(ok[i].sum()),
                    other=int((~(ok[i]|rival[i])).sum()),pairs=len(w),both=int(both.sum()),sameTop=int((top[w]==top[w^1]).sum()),
                    bothMap=int((ok[r]&ok[r+2]).sum())if code else None,switchMap=int((top[r]!=top[r+2]).sum())if code else None,
                    bothRival=int((rival[r]&rival[r+2]).sum())if code else None,
                    quadruple=int(np.prod(ok[r].reshape(-1,2)&ok[r+2].reshape(-1,2),axis=1).sum())if code else None,
                    margin=m[i].mean()))
            for comp,op in [('order',12),('pattern',24),('secondQuote',6)]:
                if comp=='secondQuote'and width:continue
                t=a[view&((alt==0)if comp=='order'else(pat==0)if comp=='pattern'else True)]
                y=t+op;assert np.all(idx[t]==idx[y])
                win=(ok[y]&~ok[t]).sum();loss=(ok[t]&~ok[y]).sum()
                est,lo,hi=ci(ok[y]*1.-ok[t]*1.,slot[t])
                d,l,h=ci(m[y]-m[t],slot[t])
                orders.append(dict(kind=label,dual=width,comparison=comp,n=len(t),topChange=(top[t]!=top[y]).sum(),gained=win,lost=loss,
                   delta=est,lo=lo,hi=hi,marginChange=d,marginLo=l,marginHi=h))
            for k in a[view&~ok]:
                errors.append(dict(row=k,kind=label,dual=width,expected=rows[k]['answer'],actual=tt.decode([int(top[k])]),margin=m[k]))
    for h in [0,1]:
        i=a[(dual==h)&(examples==1)&(policy==0)]
        agree=ok[i+2]&ok[i+4]
        for flag in [0,1]:
            v=i[ok[i]==flag]
            paired.append(dict(dual=h,wordCorrect=flag,n=len(v),bothCode=agree[ok[i]==flag].sum(),
             oneCode=(ok[v+2]^ok[v+4]).sum(),neither=(~ok[v+2]&~ok[v+4]).sum()))
    table('baseline.csv',strata);table('naturalPairs.csv',paired);table('shuffle.csv',orders)
    if errors:table('failures.csv',errors)
    neutral=a[examples==0]
    return dict(baseline=[r for r in strata if r['group']=='all'],neutral=dict(n=len(neutral),strict=int(ok[neutral].sum()),
      meaning=int((ok[neutral]|(top[neutral]==tok[idx[neutral]+8])).sum()),other=int((~np.isin(top[neutral],tok[:16])).sum()),
      first=[(tt.decode([k]),n)for k,n in collections.Counter(top[neutral].tolist()).most_common(10)]))
def causal(records):
    arms=read(C/'arms.json');j=arms.index
    active=~np.isin(slot,read(R/'audit.json')['excluded'])
    results={};tally=[];pairs=[];events=[];heads=[];examples2=[]
    for unit in [4,8]:
        pp=[dict(np.load(f))for f in files()if f.name[1]==str(unit)]
        if not pp:continue
        cat=lambda name,axis=0:np.concatenate([p[name]for p in pp],axis=axis)
        rid=cat('index');top=cat('ids')[:,:,0];opt=cat('option').astype(float);r=np.arange(len(rid));tt=idx[rid]
        m=opt[r,:,tt]-opt[r,:,tt^1];hit=top==tok[tt,None];other=(top!=tok[tt^1,None])&~hit
        kind='word'if unit==4 else 'code';use=active[rid];s=slot[rid];partner=r^(unit//2)
        up=cat('up',1).T;gate=cat('gate',1).T;z=cat('product',1).T
        for f,q in enumerate(pp):
            for h,v in enumerate(q['index']):
                records[int(v)]=dict(top=q['ids'][h].tolist(),topLogits=q['logits'][h].tolist(),options=q['option'][h].tolist(),
                     lse=q['lse'][h].tolist(),gate=q['gate'][:,h].tolist(),up=q['up'][:,h].tolist(),product=q['product'][:,h].tolist(),
                     arms=arms,valid=bool(active[v]),correct=(q['ids'][h,:,0]==tok[idx[v]]).tolist(),source=[unit,f,h])
        assert np.all(hit[use,0])
        for h in ['8','24','27']:
            mass=cat('mass'+h,1).T;value=cat('actual'+h,1).swapaxes(0,1).astype(float)
            G=gram(15 if h=='8'else 17,int(h))
            d=value-value[:,:1];size=np.sqrt(np.maximum(0,((d@G)*d).sum(-1)))
            for wide in [0,1]:
                t=r[use&(dual[rid]==wide)]
                for k,arm in enumerate(arms):
                    if not use.any()or unit==4 and arm in ['swap24','swap27','swapPair','samePair','lockRule','rule8']:continue
                    heads.append(dict(kind=kind,dual=wide,head=h,arm=arm,n=len(t),sourceMass=mass[t,k].mean(),
                              writeChange=size[t,k].mean(),upChange=abs(up[t,k]-up[t,0]).mean(),
                              productChange=abs(z[t,k]-z[t,0]).mean(),upFlip=(up[t,k]*up[t,0]<0).sum(),strict=hit[t,k].sum()))
        for sub,mask in [('all',use),('alt',pat[rid]==0),('mixed',pat[rid]==1),('letter',mode[rid]==0),('role',mode[rid]==1)]+[(topics[2*g],group[rid]==g)for g in range(4)]:
            for wide in [0,1]:
                i=r[use&mask&(dual[rid]==wide)]
                if not len(i):continue
                label=kind+'_'+sub+('_double'if wide else '_single')
                est=lambda y:ci(y[i],s[i])
                val={};dmg={};vs={}
                for k,arm in enumerate(arms):
                    if unit==4 and arm in ['swap24','swap27','swapPair','samePair','lockRule','rule8']:continue
                    avg=est(m[:,k]);change=est(m[:,k]-m[:,0])
                    val[arm]=dict(hit=int(hit[i,k].sum()),other=int(other[i,k].sum()),avg=avg,change=change)
                    tally.append(dict(group=label,arm=arm,n=len(i),frames=len(set(s[i])),strict=val[arm]['hit'],outside=val[arm]['other'],
                      mean=avg[0],delta=change[0],lo=change[1],hi=change[2]))
                for x,y in [('clean','off8'),('rot8','off8'),('clean','offPair'),('rotPair','offPair'),('clean','opposite8'),
                          ('lockPair','off8'),('lockPair','lockWrong'),('lockPair','lockRot'),('partnerPair','offPair'),('partnerPair','partnerWrong'),('partnerPair','partnerRot')]+([('samePair','swapPair'),('clean','swapPair'),('lockPair','lockRule')]if unit==8 else []):
                    vs[x+'_'+y]=est(m[:,j(x)]-m[:,j(y)])
                if wide:
                    for baseline in ['clean','rot8']:
                        v=m[:,j(baseline)]-m[:,j('off8')]
                        vs[baseline+'Interaction']=est(v-v[partner])
                for op,d,controls in [('lockPair','off8',['lockWrong','lockRot']),('partnerPair','offPair',['partnerWrong','partnerRot'])]:
                    ir=i[~hit[i,j(d)]]
                    back=ir[hit[ir,j(op)]]
                    new=i[hit[i,j(d)]&~hit[i,j(op)]]
                    net=len(back)-len(new)
                    passed=net>0 and min(vs[op+'_'+k][1]for k in [d]+controls)>0
                    dmg[op]=dict(loss=len(ir),saved=len(back),new=len(new),net=net,passed=bool(passed),
                        controls={h:int(hit[ir,j(h)].sum())for h in controls})
                    if sub=='all':
                        for y in np.unique(np.r_[ir,new]):
                            events.append(dict(row=rid[y],group=label,arm=op,damageMargin=m[y,j(d)],savedMargin=m[y,j(op)],original=m[y,0],
                                  saved=hit[y,j(op)],wrong=hit[y,j(controls[0])],rotation=hit[y,j(controls[1])],newLoss=y in new))
                gate8=bool(wide and min(vs['cleanInteraction'][1],vs['rot8Interaction'][1],vs['rot8_off8'][1],vs['clean_off8'][1])>0 and val['off8']['hit']<len(i))
                gate17=bool(unit==8 and vs['samePair_swapPair'][1]>0 and val['swapPair']['hit']<len(i))
                results[label]=dict(n=len(i),frames=len(set(s[i])),scores=val,contrasts=vs,rescue=dmg,h8=gate8,map=gate17)
                for k,y in vs.items():pairs.append(dict(group=label,comparison=k,n=len(i),avg=y[0],lo=y[1],hi=y[2]))
    for name,items in [('behavior',tally),('contrasts',pairs),('changes',events),('nodes',heads)]:
        if items:table(name+'.csv',items)
    return results
def main():
    ref=original();summary=behavior(ref);records={}
    plan=read(R/'selection.json')
    g=causal(records)if plan['rows']else {}
    summary.update(run=run,groups=g,trials=len(records),arms=len(next(iter(records.values()))['arms'])if records else 0)
    write(R/'conclusion.json',summary)
    with (R/'case_results.jsonl').open('w',encoding='utf8')as out:
        for i,row in enumerate(rows):
            y=dict(row,run=run,ids=doc['seq'][i],pos=len(doc['seq'][i])-1,region=doc['reg'][i],vocabulary=words,
                baseline={k:x[i].tolist()for k,x in ref.items()},hit=bool(ref['ids'][i,0]==tok[idx[i]]),causalResult=records.get(i))
            out.write(json.dumps(y,ensure_ascii=False,allow_nan=False)+'\n')
    write(release/'llama.json',dict(run=run,model=doc['model'],parent=dict(path='../p4783/llama.json',sha=sha(base/'p4783/llama.json')),
        evidence={k:sha(R/k)for k in ['verified.json','seal.json','audit.json','main/done.json','selection.json','case_results.jsonl','conclusion.json']+
          (['causal/done.json','causal_seal.json']if records else [])},
        nodes=['B15/H8','B17/H24','B17/H27','B18/10857 observed only'],
        boundary='zero-based, last colon, pre-O, full vocabulary first token',
        ledger={k:{z:v for z,v in x.items()if z!='scores'}for k,x in g.items()if '_all_'in k}))
    print(run,len(records),len(g))
if __name__=='__main__':main()
