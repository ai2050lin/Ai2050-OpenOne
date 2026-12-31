from p4796_readout import *
def run():
    verify(folder/'fixedLock.json')
    f=folder/'fixed'
    for k,v in read(f/'done.json').items():assert sha(f/k)==v
    v=read(f/'outputs.json');d=read(folder/'fixed.json')
    b=verified('base')+read(folder/'base/outputs.json')
    tok=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
    seqs=collections.defaultdict(set);pairs=collections.defaultdict(dict);g=collections.defaultdict(dict);rows=[]
    for j,x in enumerate(v):
        i=x['case'];c=d['cases'][i];k=x['arm'];sid=x['seq'];a=b[sid];source=x['donor']
        assert all(x[t]==d['rows'][j][t]for t in ('arm','case','seq'))
        assert c['seq']==sid and c['expected'][0]==x['target']
        if k in ('fixed','alias','wrong'):seqs[c['pair'],k].add(source)
        assert abs(x['margin']-x['score']+(x['rival'][0][1]if x['target']==x['tokens'][0]else x['logit'][0]))<.01
        ans=tok.decode(a['tokens'][:a['at']]+x['tokens'])
        result=classify(ans,x['stop'],c['label'])
        r=dict(row=j,case=i,pair=c['pair'],seq=sid,stage='short'if sid<1464 else 'plain',originalSeq=a['seq'],new=bool(c['visit']),clean=c['strict'],root=a['name'],form=a['form'],slot=a['slot'],prompt=a['prompt'],expected=c['label'],original=a['text'],answer=ans,arm=k,donor=b[source]['name'],source=source,held=result=='held',category=result,exact=x['tokens']==c['expected'],score=x['score'],margin=x['margin'],rival=tok.decode([x['competitor']]),stop=x['stop'])
        if k=='natural':pairs[c['pair'],r['stage'],a['form']][a['slot']]=i
        g[i][k]=r;rows.append(r)
    assert all(len(y)==1 for y in seqs.values())
    fail=[i for i,a in g.items()if not a['natural']['exact']]
    for r in rows:r['valid']=r['case']not in fail
    save(atlas/'fixed.csv',rows)
    with (f/'case_results.jsonl').open('w',encoding='utf8')as out:
        for y,x in zip(rows,v):out.write(json.dumps(dict(**y,trace=x),ensure_ascii=False)+'\n')
    trials=[];summary=[];allrows=[]
    for (n,stage,j),z in pairs.items():
        if len(z)!=2 or any(i in fail for i in z.values()):continue
        s=g[z['skin']];t=g[z['flesh']];r=t['natural']
        assert s['natural']['new']==r['new']
        y=dict(root=r['root'],new=r['new'],stage=stage,form=j,clean=r['clean'],different=s['natural']['expected']!=r['expected'],
          pair=n,skin=z['skin'],flesh=z['flesh'],aliasName=t['alias']['donor'],foil=t['wrong']['donor'])
        for k in s:y[k]=s[k]['held']and t[k]['held']
        trials.append(y)
    save(atlas/'fixedPairs.csv',trials)
    for mode in ('original','transfer','cleanTransfer','distinctTransfer'):
        sub=[r for r in trials if (not r['new']if mode=='original'else r['new'])and (mode!='cleanTransfer'or r['clean'])and(mode!='distinctTransfer'or r['different'])]
        if not sub:continue
        for k in g[0]:
            ii=[g[r[t]]for r in sub for t in ['skin','flesh']]
            x=dict(scope=mode,arm=k,n=len(sub),names=len(set(r['root']for r in sub)),both=sum(r[k]for r in sub),skin=sum(g[r['skin']][k]['held']for r in sub),flesh=sum(g[r['flesh']][k]['held']for r in sub),loss=sum(a['erase']['category']=='other'for a in ii),rescue=sum(a['erase']['category']=='other'and a[k]['held']for a in ii))
            summary.append(x)
        print(mode,len(sub),[(x['arm'],x['both'],x['rescue'])for x in summary if x['scope']==mode])
    save(atlas/'fixedSummary.csv',summary)
    write(folder/'transfer.json',dict(n=len(rows),fail=fail,counts=summary))
    print('fail',fail)
if __name__=='__main__':run()
