"""Primary losses, denominators and matched factual controls. No selection on effect size."""
from p4786_panel import *
from scipy.stats import t,nct
from pathlib import Path
names=['颜色','类别','用途']
atlas=ROOT/'research/gpt5/native_atlas/p4786'
rows=read(R/'rows.json');n=len(rows);idx=np.arange(n)
def col(key):return np.array([r[key]for r in rows])
task=col('task');cl=col('cl');second=col('f')==1
novel=col('split')=='new';hold=col('split')=='hold'
def mean(x):return float(np.mean(x,dtype=float)) if len(x)else None
def check(tag):
    p=R/tag
    for f,h in read(p/'done.json').items():assert sha(p/f)==h
    assert sha(p/'groups.npz')==read(p/'locked.json')['hash']
    assert sha(R/'seal.json')==read(p/'plan.json')['seal']
    a=read(p/'audit.json');assert a['peak']<.03 and a['arms']==arms
    doc=read(R/(tag+'.json'));ids=np.array(doc['cols']).ravel()
    raw=np.load(p/'output.npz');top=raw['tokens'][:,:,0]
    assert top.shape==(len(arms),n)
    assert np.isfinite(raw['logits']).all()
    ok=np.array([np.isin(top[:,i],ids[r['gold']])for i,r in enumerate(doc['rows'])]).T
    qualified=ok[0]&ok[0,idx^1]
    L=(raw['orig']-raw['den']).astype(float)
    return p,doc,raw,top,ok,qualified,L
def ci(d,z):
    if len(d)<2:return None
    rng=np.random.default_rng(4786)
    g=np.unique(z)
    s=np.array([d[z==i].sum()for i in g]);c=np.array([(z==i).sum()for i in g])
    k=rng.integers(len(g),size=(4000,len(g)))
    bd=np.quantile(s[k].sum(1)/c[k].sum(1),[.025,.975]).tolist()
    m=len(d);e=float(t.ppf(1-.025/9,m-1)*d.std(ddof=1)/np.sqrt(m))
    return dict(t=[mean(d)-e,mean(d)+e],clusters=len(g),bootstrap=bd,power=float(nct.sf(t.ppf(1-.025/9,m-1),m-1,.5*np.sqrt(m))))
def stats(tag):
    p,doc,raw,top,ok,q,L=check(tag)
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    decode=lambda x:tok.decode([int(x)],skip_special_tokens=False)
    eligible=np.array([bool(x['gold'])for x in doc['rows']])
    target=1+task;out=[];part={}
    for name,sel in [('new',novel),('hold',hold),('alias',col('split')=='alias'),('fit',col('split')=='fit')]:
        for j in range(3):
            b=sel&second&(task==j);ii=idx[b&q];a=j+1
            effect=L[5,ii]-L[a,ii];interval=ci(effect,cl[ii]);lost=ii[~ok[a,ii]]
            blocked=ii[~ok[11,ii]]
            entry=dict(split=name,task=j,total=int(b.sum()),valid=int((eligible&b).sum()),first=int(ok[0,idx[b]^1].sum()),second=int(ok[0,b].sum()),qualified=len(ii),
               damage=[mean(L[0,ii]-v[ii]) for v in L[:7]],shared=mean(L[0,ii]-L[10,ii]),net=mean(effect),ci=interval,
               passes=bool(name=='new' and len(ii)>=57 and mean(effect)>.05 and interval['t'][0]>0),
               losses=len(lost),equalLoss=int((~ok[5,ii]).sum()),restored=int(ok[6,lost].sum()),
               route=mean(L[0,ii]-L[11,ii]),med=mean(L[12,ii]-L[11,ii]),medPeer=mean(L[13,ii]-L[11,ii]),blocked=len(blocked),medHit=int(ok[12,blocked].sum()),peerHit=int(ok[13,blocked].sum()))
            for key,k in [('same',7),('different',8),('alias',9)]:
                di=col(key);u=ii[(di[ii]>=0)&q[di[ii]]]
                v=u[~ok[a,u]]
                entry[key+'Test']=dict(n=len(u),lost=len(v),reform=int(ok[6,v].sum()),donor=int(ok[k,v].sum()),adv=mean(L[6,u]-L[k,u]),sameClass=int((cl[u]==cl[di[u]]).sum()))
            u=ii
            for key in ['same','alias']:u=u[(col(key)[u]>=0)&q[col(key)[u]]]
            entry['aliasVsSame']=[len(u),mean(L[9,u]-L[7,u])]
            out.append(entry)
    for a in (0,1,2):
        for b in range(a+1,3):
            ids={rows[i]['sid']:int(i) for i in idx[novel&second&q&(task==a)]}
            pairs=[(ids[rows[i]['sid']],int(i))for i in idx[novel&second&q&(task==b)] if rows[i]['sid'] in ids]
            d=[L[b+1,i]-L[a+1,i]+L[a+1,j]-L[b+1,j]for i,j in pairs]
            part[str(a)+str(b)]=dict(n=len(pairs),ownMinusOther=mean(np.array(d)/2),pairs=pairs)
    write(p/'stats.json',dict(summary=out,matched=part))
    with (p/'cases.jsonl').open('w',encoding='utf8')as f:
        for i,r in enumerate(rows):
            print(json.dumps(dict(id=i,text=r['text'],answers=r['answers'],valid=bool(eligible[i]),both=bool(q[i]),arms=[dict(mode=a,winner=decode(top[h,i]),hit=bool(ok[h,i]),lp=float(L[h,i]),logit=float(raw['orig'][h,i]),logZ=float(raw['den'][h,i]),available=bool(a not in ('alias','same','different') or r[a]>=0)) for h,a in enumerate(arms)]),ensure_ascii=False),file=f)
    print(tag,[(x['qualified'],x['net'],x['losses'],x['restored'])for x in out[:3]],flush=True)
    return q
if __name__=='__main__':
    if len(sys.argv)>1:stats(sys.argv[1])
    else:
        Q=np.stack([stats(k)for k in MODELS])
        both=Q.all(0)
        cross=[]
        for split in ['new','hold','alias','fit']:
            for a in range(3):
                i=idx[both&second&(task==a)&(col('split')==split)]
                cross.append(dict(split=split,task=a,n=len(i),ids=i.tolist(),names=col('name')[i].tolist()))
        write(R/'common.json',cross)
