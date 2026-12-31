from p4797_lock import *
from p4793_stats import paired
def main(stage='route'):
    verify(R/'lock.json');atlas.mkdir(exist_ok=True,parents=True)
    b=verified('base');v=verified(stage)
    d=read(R/'test.json');p=read(R/'panel.json')
    tok=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
    with np.load(R/stage/'trace.npz')as f:h={k:f[k]for k in f}
    with np.load(R/stage/'qkv.npz')as f:kv={k:f[k]for k in f}
    save(atlas/'natural.csv',[{k:x[k]for k in 'seq entity name alias fit food echo added form slot label prompt text colors at state stop'.split()}for x in b])
    records=[];grid=[];node=[];units=[];g=collections.defaultdict(dict)
    for j,t0 in d['teams'].items():
        z=np.load(R/f'base/mlp{j}.npz')
        for k,num in enumerate(t0['units']+t0['ctrl']):
            units.append(dict(layer=j,rank=k+1,role='candidate' if k<16 else 'control',unit=num,score=t0['top'][k],gain=z['scale'][num],norm=z['norm'][num]))
        for i,(u,mode,don)in enumerate(d['refs']):
            a=b[u]
            for k,num in enumerate(t0['units']):
                gate,up,prod,post=h['nodes'+j][i,:,k]
                node.append(dict(layer=j,unit=num,seq=u,entity=a['entity'],word=a['name'],form=a['form'],part=a['slot'],position=d['spans'][u][-1],op=mode,supply=don,gate=gate,up=up,z=prod,post=post))
    save(atlas/'units.csv',units);save(atlas/'nodes.csv',node)
    for j,x in enumerate(v):
        assert all(x[k]==t for k,t in d['rows'][j].items())
        i=x['case'];a=b[x['seq']];c=d['cases'][i];r=d['pairs'][c['pair']];k=x['arm']
        assert x['target']==c['expected'][0]
        text=tok.decode(a['tokens'][:a['at']]+x['tokens']);colors,step,state=parse(text,x['stop'])
        assert abs(x['margin']-x['score']+(x['rival'][0][1]if x['target']==x['tokens'][0]else x['logit'][0]))<.01
        y=dict(row=j,case=i,pair=c['pair'],seq=x['seq'],arm=k,root=r['root'],name=r['word'],series=r['alias'],form=r['form'],part=a['slot'],label=a['label'],fit=a['fit'],echo=a['echo'],food=a['food'],added=a['added'],prompt=a['prompt'],original=a['text'],history=tok.decode(a['tokens'][:a['at']]),answer=text,stop=x['stop'],state=state,colors=colors,held=state=='single'and colors==[a['label']],switched=state=='single'and colors!=[a['label']],exact=x['tokens']==c['expected'],score=x['score'],against=x['score']-x['margin'],margin=x['margin'],target=tok.decode([x['target']]),rival=tok.decode([x['competitor']]),winner=tok.decode(x['tokens'][:1]),position=len(d['seq'][x['seq']])-1,donor=d['refs'][x['donor']][0],foreign=r['k'],sameLength=len(d['spans'][r['k']])==len(d['spans'][x['seq']]),strict=bool(r['pair']and r['pair']['strict']),base=x['base'],norm=float(h['change'][j,0]),change=float(h['change'][j,1]),vdelta=float(h['change'][j,2]))
        if k=='natural':
            i0=x['base'];i1=x['opposite'];idx=kv['mask'][i0]
            assert np.array_equal(idx,kv['mask'][i1])
            for key in ('v','k'):y[key+'diff']=float(abs(kv[key][i0,idx]-kv[key][i1,idx]).max())
            for m,arm in enumerate(['natural','q','k','l','qk','ql','kl','qkl']):
                for u,head in enumerate(d['heads']):
                    N,L,A=h['grid'][j,m,u]
                    grid.append(dict(case=i,seq=x['seq'],arm=arm,head=head,root=r['root'],name=r['word'],part=a['slot'],N=N,L=L,prob=A,shift=A-h['grid'][j,0,u,2]))
        y['dm']=y['margin']-g[i]['natural']['margin']if k!='natural'else 0.
        records.append(y);g[i][k]=y
    fail=[i for i in g if not g[i]['natural']['exact']]
    for i,a in g.items():
        assert list(a)==d['cases'][i]['arms']
        for x in a.values():x['valid']=i not in fail and i^1 not in fail
    save(atlas/'responses.csv',records);save(atlas/'grid.csv',grid)
    with (R/'case_results.jsonl').open('w',encoding='utf8')as f:
        for a in b:f.write(json.dumps(dict(stage='base',trace=a),ensure_ascii=False)+'\n')
        for y,x in zip(records,v):f.write(json.dumps(dict(stage=stage,trace=x,**y),ensure_ascii=False)+'\n')
    def summarize(ids):
        def mean(z):return float(np.mean(z))if z else None
        detail={}
        arms=list(dict.fromkeys(y['arm']for y in records))
        for k in arms:
            take=[i for i in ids if k in g[i]]
            if not take:continue
            ys=[g[i][k]for i in take]
            injury={'only':'erase','onlyCtrl':'erase','vAlias':'erase','vWrong':'erase','restoreV':'off','alias':'off','wrong':'off'}.get(k)
            bad=[i for i in take if injury and not g[i][injury]['held']]
            pairs=[i for i in take if i%2==0 and i+1 in take]
            def both(i,arm):return all(g[a][arm]['held']for a in [i,i+1])
            detail[k]=dict(n=len(take),held=sum(y['held']for y in ys),exact=sum(y['exact']for y in ys),switched=sum(y['switched']for y in ys),limit=sum(y['stop']=='limit'for y in ys),
                both=sum(both(i,k)for i in pairs),pairs=len(pairs),damaged=len(bad),rescue=sum(g[i][k]['held']for i in bad),harm=sum(not g[i][k]['held']for i in take if injury and i not in bad),
                mad=mean([abs(y['dm'])for y in ys]),dm=mean([y['dm']for y in ys]),V=mean([y['vdelta']for y in ys]),write=mean([y['change']for y in ys]))
        return dict(roots=len(set(g[i]['natural']['root']for i in ids)),arms=detail,
            shifts={k:[mean([abs(x['shift'])for x in grid if x['case']in ids and x['arm']==k and x['head']==head])for head in d['heads']]for k in ['q','k','l','ql','qkl']},
            joint=mean([abs(g[i]['ql']['dm']-g[i]['q']['dm']-g[i]['l']['dm'])for i in ids]))
    all0=[i for i in g if g[i]['natural']['valid']]
    def orig(i):return g[i]['natural']
    clean=[i for i in all0 if not(orig(i)['food']or orig(i)['echo']) and orig(i)['pair']not in (8,30)]
    step0=[i for i in clean if not orig(i)['history'] and not orig(i^1)['history'] and orig(i)['position']==orig(i^1)['position']]
    groups=dict(all=all0,clean=clean,step0=step0,equalK=[i for i in step0 if orig(i)['sameLength']],matched=[i for i in all0 if 'alias'in g[i]],strict=[i for i in all0 if orig(i)['strict']])
    for i in all0:
        for k in ('onlyCtrl','vAlias','vWrong'):
            if k in g[i]:assert abs(g[i][k]['norm']-g[i]['only']['norm'])<.01
    report=dict(groups=groups,summary={k:summarize(ids)for k,ids in groups.items()},fail=fail,N=len(b),arms=len(records),pairs=len(d['pairs']),
        errors={k:float(val)for k,val in h.items()if not val.ndim},diff={k:max(orig(i)[k+'diff']for i in g)for k in 'kv'},rows=len(node),cache=read(R/stage/'audit.json'))
    write(R/'stats.json',report)
    print('replay fail',fail,'k,v',report['diff'])
    for k,t0 in report['summary']['all']['arms'].items():print(k,*[t0[a]for a in 'n held exact switched limit both damaged rescue harm'.split()],round(t0['mad'],4),round(t0['V'],4))
if __name__=='__main__':main()
