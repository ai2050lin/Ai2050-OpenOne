"""P4791 local seal. Read-only verification via the verify subcommand."""
from p4791_bridge import *
def verify():
    for k,h in read(R/'verified.json').items():
        if not k.startswith('models') or 'weights' in sys.argv:assert sha(ROOT/k)==h,k
    groups=read(R/'groups.json');stages={}
    for folder,n in [(R/'discovery',454),(R,3381),(U,3381),(L,1045),(B,1463)]:
        for k,h in read(folder/'seal.json').items():assert sha(ROOT/k)==h,k
        p=folder/'glm';d=read(p/'done.json')
        for k,h in d.items():assert sha(p/k)==h,k
        assert sha(folder/'seal.json')==read(p/'plan.json')['seal']
        if folder==R/'discovery':
            m=np.load(p/'native.npz');oldtr=np.load(old/'glm/trace.npz')
            assert all(m[f'z{j}'].shape==(n,13696)for j in range(29,36))
            err=float(abs(m['target']-oldtr['z0'][2,:,oldtr['keep'].tolist().index(1925)]).max());assert err<.001
            stages['discovery']=dict(run=sha(p/'done.json'),n=n,replay=err)
            continue
        a=read(folder/('check.json'if folder in (R,U)else 'conclusion.json'))
        assert a['run']==sha(p/'done.json') and a['n']==n==len(lines(folder))==len(read(p/'outputs.json'))
        assert read(folder/'glm.json')['groups']==groups
        stages[folder.name]=a
    result=dict(phase=4791,model=read(R/'glm.json')['model'],target=[36,1925],control=[36,7888],stages=stages,
        generated=sum(a['n'] for k,a in stages.items()if k!='discovery'),offline=True,
        natural=read(R/'natural.json'),upstream=read(U/'conclusion.json'),vocab=read(R/'vocab_stats.json'),
        verdict='Gate category association and upstream cohort modulation replicated. Local token preference. Semantic specificity and a general single-unit rescue chain unconfirmed.')
    assert sum(v['flip']for v in result['vocab'])==3 and sum(v['flowerSign']for v in result['vocab'])==449
    for path,n in [('native',452),('upstream',224),('content',2508),('vocab',483)]:
        assert len(list(csv.DictReader((atlas/(path+'.csv')).open(encoding='utf-8-sig'))))==n
    for f in [R/'README.md',atlas/'README.md']:
        for k in re.findall(r'\]\(([^)]+)\)',f.read_text('utf8')):assert (f.parent/k).is_file(),k
    if 'verify'in sys.argv:assert result==read(R/'conclusion.json')
    else:
        assert not(R/'final.json').exists()
        write(R/'conclusion.json',result)
    files=sorted(f for f in [*src.glob('p4791*.py'),*R.rglob('*'),*atlas.rglob('*')]if f.is_file()and f!=R/'final.json')
    hashes={str(f.relative_to(ROOT)):sha(f) for f in files};size=sum(f.stat().st_size for f in files)
    if 'verify'in sys.argv:assert read(R/'final.json')['sha256']==hashes
    else:write(R/'final.json',dict(phase=4791,local=time.strftime('%F %T'),bytes=size,sha256=hashes,retention='Local replication: inputs, hashes, pre-registered and supplemental designs, GPU execution, per-token natural and intervened trajectories, native traces, derived scores and annotated atlas. No central submission.'))
    print(len(files),round(size/2**20,2),'MiB',result['generated'],'generations, paths OK',stages['discovery'])
if __name__=='__main__':verify()
