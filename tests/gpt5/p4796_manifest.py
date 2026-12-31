from p4796_readout import *
def main():
    chk='verify'in sys.argv
    verify(old/'verified.json','weights'in sys.argv);verify_old()
    for doc in (folder/'seal.json',R/'seal.json',R/'lock.json'):verify(doc)
    d=read(R/'test.json');st=read(folder/'stats.json')
    assert json.loads(json.dumps(define()))==d['units']
    rows=[json.loads(x)for x in (folder/'case_results.jsonl').read_text('utf8').splitlines()]
    g=load();off=0;audit={};tok=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
    for stage,root,n in [('plain',folder/'base',1146),('short',R/'base',1464),('route',R/'route',2680)]:
        for k,v in read(root/'done.json').items():assert sha(root/k)==v
        samples=read(root/'outputs.json');assert len(samples)==n
        check=max(read(root/'audit.json')['checks']);assert check<.1
        audit[stage]=dict(n=n,check=check)
        for j,r in enumerate(samples):
            m=rows[off+j];assert m['stage']==stage and m['trace']==r
            if stage=='route':
                a=b[r['seq']]
                assert m['answer']==tok.decode(a['tokens'][:a['at']]+r['tokens'])
                assert m['held']==(classify(m['answer'],r['stop'],m['target'])=='held')
                assert np.isclose(m['margin'],m['score']-m['against'])
                if m['arm']=='natural':assert m['valid']==m['exact']
            else:assert r['seq']==j
        if stage=='short':b=samples
        off+=n
    assert len(rows)==off==5290
    assert len(g)==116
    for i,c in enumerate(d['cases']):
        assert list(g[i])==c['arms']
        q=d['pairs'][c['pair']]
        for k in ('alias','wrong'):
            a=b[g[i][k]['donorSeq']]
            assert a['entity']==(q['root']if k=='alias'else q['wrong'])
            assert a['slot']==b[c['seq']]['slot']and a['form']==b[c['seq']]['form']
            assert (a['colors'][0]==c['label'])==(k=='alias'or c['common'])
    v=[i for i,h in g.items() if h['natural']['full']and h['natural']['valid']and g[i^1]['natural']['valid']]
    for r in st['summary']:
        if r['scope']!='all'or r['role']!='both':continue
        arm=r['arm']
        assert len(v)==r['n']and sum(g[i][arm]['held']for i in v)==r['held']
        assert sum(g[i][arm]['held']and g[i]['erase']['category']=='other'for i in v)==r['rescue']
    h=np.load(R/'route/trace.npz')
    for k,tol in [('rebuild',.01),('attention',.01),('equal',.0001),('product',.03)]:
        audit['route'][k]=float(h[k]);assert float(h[k])<tol
    for layer in ('36','38'):
        a=h['cells'+layer];assert np.allclose(a[:,0]*a[:,1],a[:,2],atol=.03)
    assert np.allclose(h['sources'][:,:,1].sum(1),1,atol=.001)
    for name,n in [('natural',2610),('units',1024),('responses',2680),('nodes',80*8*64)]:
        with (atlas/(name+'.csv')).open(encoding='utf-8-sig')as f:assert len(list(csv.DictReader(f)))==n
    verify(folder/'fixedLock.json');fixed=folder/'fixed'
    for k,val in read(fixed/'done.json').items():assert sha(fixed/k)==val
    a=read(fixed/'outputs.json')
    y=[json.loads(x)for x in (fixed/'case_results.jsonl').read_text('utf8').splitlines()]
    assert len(a)==len(y)==4530
    combined=b+read(folder/'base/outputs.json');seeds=collections.defaultdict(set)
    for x,r in zip(a,y):
        assert x==r['trace']
        orig=combined[r['seq']]
        assert r['answer']==tok.decode(orig['tokens'][:orig['at']]+x['tokens'])
        if x['arm']=='natural':assert r['valid']==r['exact']
        if x['arm']in ('fixed','alias','wrong'):seeds[r['pair'],r['arm']].add(x['donor'])
    assert len(seeds)==114 and all(len(x)==1 for x in seeds.values())
    hh=np.load(fixed/'trace.npz');audit['fixed']=dict(n=len(a),check=max(read(fixed/'audit.json')['checks']))
    assert audit['fixed']['check']<.1
    for k,tol in [('rebuild',.01),('attention',.01),('equal',.0001),('product',.03)]:
        audit['fixed'][k]=float(hh[k]);assert float(hh[k])<tol
    off+=len(a)
    obj=dict(phase=4796,local=True,model=d['model'],power=read(R/'panel.json')['power'],records=off,audit=audit,stats=st,transfer=read(folder/'transfer.json'),
         origin=read(folder/'readout.json'),verdict='Primary has no eligible two-form pairs. Conditional mechanism diagnostics only. No claim of identity binding.')
    if 'checkonly'in sys.argv:print(audit);return
    for file in (folder/'README.md',atlas/'README.md'):
        for path in re.findall(r'\]\(([^)]+)\)',file.read_text('utf8')):
            if not chk and path in ('final.json','conclusion.json'):continue
            assert (file.parent/path).is_file(),path
    if chk:assert read(folder/'conclusion.json')==obj
    else:assert not(folder/'final.json').exists();write(folder/'conclusion.json',obj)
    files=sorted(p for p in [*src.glob('p4796*.py'),*atlas.rglob('*'),*folder.rglob('*')]if p.is_file()and p!=folder/'final.json')
    h=links(files);size=sum(p.stat().st_size for p in files)
    if chk:assert h==read(folder/'final.json')['sha256']
    else:write(folder/'final.json',dict(sha256=h,time=time.strftime('%F %T'),bytes=size,usage='Local GLM research. Materials, scripts, interventions, errors, generated answers, diagnostic map and paired audit.'))
    print('OK',len(h),round(size/2**20,2),'MiB',off)
if __name__=='__main__':main()
