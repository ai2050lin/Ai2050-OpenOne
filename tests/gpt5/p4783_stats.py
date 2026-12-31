"""Clustered contrasts, paired qualifications and retained trials for P4783."""
from p4783_audit import *
@lru_cache(None)
def boot(n):return np.random.default_rng(4783).multinomial(n,np.full(n,1/n),5000)/n
def ci(y,i):
    bins,q=np.unique(slot[i],return_inverse=True)
    if not len(i):return [None]*3
    v=np.bincount(q,weights=y[i])/np.bincount(q)
    return [float(v.mean()),*np.percentile(boot(len(v))@v,[2.5,97.5]).tolist()]
def table(file,ar):
    with (release/file).open('w',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(ar[0]));w.writeheader();w.writerows(ar)
def join(k,axis=0):return np.concatenate([p[k]for p in files],axis=axis)
def load():
    global files,valid,opt,ids,logits,m,sem,case,main,hit,meaning,U,G,Z,z,qual,lse,prob,passed,bound,formatOnly
    files=[np.load(part(i))for i in range(0,N,256)]
    valid=~np.isin(slot,read(R/'audit.json')['excluded'])
    ids=join('ids');opt=join('option').astype(float);logits=join('logits');lse=join('lse').astype(float)
    t=2*group+topic
    m=opt[a,:,idx]-opt[a,:,idx^1]
    levels=np.logaddexp(opt[:,:,:8],opt[:,:,8:16])
    sem=levels[a,:,t]-levels[a,:,t^1];case=opt[a,:,t+8*rev]-opt[a,:,t+8*(1-rev)]
    prob=np.exp(levels[a,:,t]-lse)
    main=np.where(code[:,None],m,sem)
    hit=ids[:,:,0]==tokens[idx,None]
    meaning=(ids[:,:,0]==tokens[t,None])|(ids[:,:,0]==tokens[t+8,None])
    formatOnly=meaning&~hit
    U,G,z,Z=[join(k,1).T.astype(float)for k in ['up','gate','before','product']]
    qual=[];passed=np.zeros(N,bool)
    for g in range(4):
      for h in range(2):
       for e,c in [(1,0),(1,1),(0,0)]:
        for b in [0,1]:
            mask=valid&(group==g)&(mode==h)&(examples==e)&(code==c)&(rev==b)
            i=a[mask&~same];w=i[::2]
            k=int(hit[i,0].sum());n=len(i);both=int((hit[w,0]&hit[w^1,0]).sum())
            passed[mask]=qualified=(k>.75*n and both>.5*len(w))
            qual.append(dict(domain=topics[2*g],mode=h,examples=e,code=c,reverse=b,n=n,strict=k,both=both,pairs=len(w),eligible=qualified))
    bound=valid&(examples==0)&meaning[:,0]&(abs(case[:,0])<=1)
def estimate(i,codes):
    summary={};inter={}
    for h,k in enumerate(arms):
        y=main
        summary[k]=dict(ok=int(hit[i,h].sum()),topic=int(meaning[i,h].sum())if not codes else None,
            formats=int(formatOnly[i,h].sum())if not codes else None,
            avg=ci(y[:,h],i),change=ci(y[:,h]-y[:,0],i),spelling=ci(case[:,h],i)if not codes else None,
            changed=int((ids[i,h,0]!=ids[i,0,0]).sum()),lost=int((hit[i,0]&~hit[i,h]).sum()),
            upAbs=ci(abs(U[:,h]-U[:,0]),i),flips=int((U[i,h]*U[i,0]<0).sum()))
    for k,x,b in [('damage','clean','H4off'),('overPeer','H5match','H4off'),('edge','clean','H4onlyV'),
            ('rescue','H4restoreV','H4off'),('overWrong','H4restoreV','H4wrong'),('overRot','H4restoreV','H4rotate'),
            ('target','clean','H8selected'),('vsRot','H8rot','H8selected'),('vsOther','H8other','H8selected'),
            ('mapping','samePair','rulePair'),('ruleLoss','clean','rulePair'),('speaker','clean','H8speaker')]:
        inter[k]=ci(main[:,j(x)]-main[:,j(b)],i)
    win=lambda *ks:bool(len(i))and all(inter[x][1]>0 for x in ks)
    n=lambda x:summary[x]['ok']
    chain=win('damage','overPeer','edge','rescue','overWrong','overRot')and n('clean')>n('H4off')<n('H4restoreV')
    sel=win('target','vsRot','vsOther')and n('clean')>n('H8selected')
    return dict(n=len(i),slots=len(set(slot[i])),eligible=bool(len(i)and passed[i].all()),scores=summary,contrasts=inter,
                numericChain=chain,numericSel=sel,numericMap=bool(codes and win('mapping')and n('rulePair')<n('clean')),
                damaged=i[hit[i,0]&~hit[i,j('H4off')]].tolist(),
                rescue=i[hit[i,0]&~hit[i,j('H4off')]&hit[i,j('H4restoreV')]].tolist())
def mainrun():
    load();check_write(R,2<<30);release.mkdir(exist_ok=True)
    print('qualification',[(r['domain'],r['mode'],r['examples'],r['code'],r['reverse'],r['strict'],r['both'])for r in qual if not r['eligible']])
    results={};tally=[];coefs=[];ledger={};switches=[]
    for name,e,c in [('word',1,0),('code',1,1),('bare',0,0)]:
        vis=valid&(examples==e)&(code==c)
        for label,cut in [('all',valid),('eligible',passed),('letter',mode==0),('role',mode==1),('new',group!=3),('eligibleNew',passed&(group!=3))]+[(topics[2*h],group==h)for h in range(4)]:
          for contrast,sel in [('different',~same),('same',same),('both',valid)]:
            i=a[vis&cut&sel]
            if not len(i):continue
            key='_'.join([name,label,contrast]);u=estimate(i,c)
            if contrast=='different':
                # Opposite distractor vs equal distractor, keeping queried quote fixed.
                peer=a^(4>>who)
                y=main[:,0]-main[:,j('H8speaker')]
                u['contrasts']['speakerInteraction']=ci(y-y[peer],i)
            results[key]=u
            if label=='all':ledger[key]={t:y for t,y in u.items()if t!='scores'}
            for k,v in u['scores'].items():
                if not e and j(k)>=j('rule24')and k not in ['allRule','headerPair']:continue
                tally.append(dict(group=key,eligible=u['eligible'],arm=k,n=len(i),strict=v['ok'],topic=v['topic'],formatErrors=v['formats'],
                  margin=v['avg'][0],delta=v['change'][0],lo=v['change'][1],hi=v['change'][2],caseMargin=v['spelling'][0]if not c else None,
                  absUp=v['upAbs'][0],upFlip=v['flips'],changed=v['changed'],lost=v['lost']))
            for k,v in u['contrasts'].items():
                if not e and k in ['mapping','ruleLoss']:continue
                coefs.append(dict(group=key,contrast=k,n=len(i),estimate=v[0],lo=v[1],hi=v[2]))
    table('qualification.csv',qual);table('behavior.csv',tally);table('contrasts.csv',coefs)
    for k in ['clean','H4off','H8selected','H8rule','headerPair','allRule']:
        h=j(k)
        for b,mask in [('demo',examples==1),('bare',examples==0),('boundary',bound)]:
            i=a[valid&mask&(code==0)]
            if b=='boundary'and len(i)<20:continue
            switches.append(dict(group=b,arm=k,n=len(i),strict=hit[i,h].sum(),topic=meaning[i,h].sum(),wrongCase=formatOnly[i,h].sum(),
                pureFlip=(meaning[i,h]&meaning[i,0]&(ids[i,h,0]!=ids[i,0,0])).sum(),
                targetToWrong=(hit[i,0]&formatOnly[i,h]).sum(),wrongToTarget=(formatOnly[i,0]&hit[i,h]).sum(),
                mean=case[i,h].mean(),change=(case[i,h]-case[i,0]).mean()))
    table('case.csv',switches)
    write(R/'conclusion.json',dict(run=run,qualified=qual,groups=results,usable=int(valid.sum()),boundary=a[bound].tolist()))
    with (R/'case_results.jsonl').open('w',encoding='utf8')as file:
        for i,row in enumerate(rows):
            r=dict(row,run=run,valid=bool(valid[i]),eligible=bool(passed[i]),position=len(doc['seq'][i])-1,input_ids=doc['seq'][i],regions=doc['reg'][i],
               arms=arms,words=words,top3=ids[i].tolist(),logits=logits[i].tolist(),options=opt[i].tolist(),m=m[i].tolist(),
               correct=hit[i].tolist(),gate=G[i].tolist(),up=U[i].tolist(),product=Z[i].tolist(),before=z[i].tolist(),
               main=main[i].tolist(),case=case[i].tolist()if not code[i]else None,prob=prob[i].tolist()if not code[i]else None,lse=lse[i].tolist())
            file.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    write(release/'llama.json',dict(run=run,model=doc['model'],parent=dict(path='../p4782/llama.json',sha=sha(base/'p4782/llama.json')),
        evidence={k:sha(R/k)for k in ['verified.json','seal.json','audit.json','compact/done.json','compact_seal.json','case_results.jsonl','conclusion.json']},
        nodes=['B14/H4','B15/H8','B17/H24','B17/H27','B18/10857'],peer='B14/H5',
        boundary='9 cue positions; all suffix, final colon, first output, zero-based. Pre-O, pre-Down.',ledger=ledger))
    print(run,len(tally),len(coefs))
if __name__=='__main__':mainrun()
