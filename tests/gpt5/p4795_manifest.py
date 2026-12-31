"""Check original outputs, factual scoring, paired contrasts, native coordinates and local seals."""
from p4795_stats import *
import sys
def main():
    chk='verify' in sys.argv
    for file in ('verified','seal','lock','retry','route','extraLock'):
        verify(R/(file+'.json'),'weights' in sys.argv)
    panel=read(R/'panel.json');st=read(R/'stats.json')
    assert st['fail']==[] and panel['power']['need']==72
    q=[json.loads(x) for x in (R/'case_results.jsonl').read_text('utf8').splitlines()]
    off=0;by=collections.defaultdict(dict);audit={}
    for stage,n in [('base',1164),('route',3080),('extra',1558)]:
        v=verified(stage);assert len(v)==n
        report=read(R/stage/'audit.json');audit[stage]=dict(n=n,error=max(report['checks']))
        assert audit[stage]['error']<.1
        if stage=='base':
            b=v;assert choose(b)==read(R/'test.json')['route']
        else:
            h=np.load(R/stage/'trace.npz');cells=h['cells']
            assert cells.shape==(n,3,32) and np.isfinite(cells).all() and np.allclose(cells[:,0]*cells[:,1],cells[:,2],atol=.03)
            for k,tol in [('zero',.01),('attention',.01),('equal',.0001),('product',.03)]:
                audit[stage][k]=float(h[k]);assert float(h[k])<tol
        for j,a in enumerate(v):
            u=q[off+j];assert u['stage']==stage and u['trace']==a
            if stage=='base':
                assert b[j]['prompt']==panel['rows'][j]['prompt']
                continue
            key=u['arm'];idx=u['case'];assert key not in by[idx]
            by[idx][key]=u
            y=b[u['seq']];assert u['prompt']==y['prompt']
            assert u['answer']==tok.decode(y['tokens'][:max(0,y['at'])]+a['tokens'])
            assert np.isclose(u['margin'],u['score']-u['second'])
            if u['task']=='color':assert classify(u['answer'],a['stop'],u['color'])==u['category']
            if key in ('natural','repeat'):assert u['exact'] and u['answer']==y['text']
        off+=n
    assert off==len(q)==5802 and len(by)==238 and all('repeat'in g for g in by.values())
    fruit=[g for g in by.values() if g['natural']['scope']=='fruit']
    assert len(fruit)==26 and len(set(g['natural']['entity']for g in fruit))==13
    for r in st['counts']:
        if r['scope']not in ['fruit','fruit1','fruit2']:continue
        a=[g[r['arm']]for g in fruit if r['arm']in g and (r['scope']=='fruit'or g['natural']['first']==(r['scope']=='fruit1'))]
        assert len(a)==r['n'] and sum(not y['exact']for y in a)==r['changed']
        for key in ('held','other','unclear','missing','limit'):assert sum(y['category']==key for y in a)==r[key]
    damage=[g for g in fruit if g['erase']['category']=='other']
    assert len(damage)==5 and [sum(g[k]['category']=='held'for g in damage)for k in ('only','onlyCtrl','eraseZ','wideBack')]==[4,0,0,5]
    z=[(g['foreignCut']['margin']-g['cut']['margin'])-(g['foreignMatch']['margin']-g['match']['margin']) for g in fruit]
    assert np.isclose(np.mean(z),read(R/'bridge.json')['results'][0]['net'])
    for name,size in [('units',512),('natural',1164),('field',2816),('heads',704),('nodes',41472),('responses',4638)]:
        with (atlas/(name+'.csv')).open(encoding='utf-8-sig')as f:assert len(list(csv.DictReader(f)))==size
    obj=dict(phase=4795,local=True,model=panel['model'],power=panel['power'],audit=audit,
             records=off,primary_names=13,actualSeed=4795,planSeedError='base/plan.json lists 4794. Executed manual_seed(4795), greedy.',
             verdict='Primary underpowered and no excess losses. Conditional B26 rescue 4/5 vs 0/5 post hoc. B36 clamp 0/5. Fruit specificity, mediation, identity and blind prediction unproven.',
             stats=st,bridge=read(R/'bridge.json')['results'])
    if 'checkonly' in sys.argv:print('checked',audit);return
    for file in (R/'README.md',atlas/'README.md'):
        for path in re.findall(r'\]\(([^)]+)\)',file.read_text('utf8')):
            if not chk and path in ('final.json','conclusion.json'):continue
            assert (file.parent/path).is_file(),path
    if chk:assert read(R/'conclusion.json')==obj
    else:assert not(R/'final.json').exists();write(R/'conclusion.json',obj)
    files=sorted(p for p in [*src.glob('p4795*.py'),*atlas.rglob('*'),*R.rglob('*')]if p.is_file()and p!=R/'final.json')
    h=links(files);size=sum(p.stat().st_size for p in files)
    if chk:assert h==read(R/'final.json')['sha256']
    else:write(R/'final.json',dict(sha256=h,time=time.strftime('%F %T'),bytes=size,usage='Local GLM research. Materials, scripts, interventions, errors, generated answers, diagnostic map and paired audit.'))
    print('OK',len(h),round(size/2**20,2),'MiB',off)
if __name__=='__main__':main()
