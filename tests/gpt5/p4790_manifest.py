"""Assemble the local result and verify without changing the frozen inputs or GPU snapshots."""
from p4790_audit import *
def verify():
    for k,h in read(R/'verified.json').items():
        if not k.startswith('models'):assert sha(ROOT/k)==h,k
    stages=[]
    for root,n in [(R,1836),(H,2068),(R/'edges',1176),(R/'hold',3280)]:
        for k,h in read(root/'seal.json').items():assert sha(ROOT/k)==h,k
        p=root/'glm'
        for k,h in read(p/'done.json').items():assert sha(p/k)==h,k
        assert sha(root/'seal.json')==read(p/'plan.json')['seal']
        a=read(root/'check.json') if root in [R,H] else read(root/'conclusion.json')['audit']
        assert a['run']==sha(p/'done.json') and a['n']==n==len(data(root))==len(read(p/'outputs.json'))
        assert read(root/'glm.json')['shared']==doc['shared']
        stages.append(a)
    assert sum(k['stop']['limit']for k in stages)==220
    assert sum(k['zMatch']for k in read(R/'hold/sign.json'))==655
    assert len(list(csv.DictReader((atlas/'native.csv').open(encoding='utf-8-sig'))))==4086
    result=dict(phase=4790,model=doc['model'],units=doc['shared'],offline=True,stages=stages,total=sum(k['n']for k in stages),
       verdict='Limited causal modulation. Strict donor and general necessity criteria unmet. Single-node generalization failed.',
       screen=read(R/'screen.json'),donor=read(H/'summary.json'),edges=read(R/'edges/conclusion.json'),hold=read(R/'hold/conclusion.json'),postHoc=read(R/'hold/sign.json'))
    if 'verify'in sys.argv:assert result==read(R/'conclusion.json')
    else:
        assert not (R/'final.json').exists()
        write(R/'conclusion.json',result)
    for f in [R/'README.md',atlas/'README.md']:
        for k in re.findall(r'\]\(([^)]+)\)',f.read_text('utf8')):assert (f.parent/k).is_file(),k
    files=sorted(f for f in [*src.glob('p4790*.py'),*R.rglob('*'),*atlas.rglob('*')]if f.is_file()and f!=R/'final.json')
    hashes={str(f.relative_to(ROOT)):sha(f) for f in files};size=sum(f.stat().st_size for f in files)
    if 'verify'in sys.argv:assert read(R/'final.json')['sha256']==hashes
    else:write(R/'final.json',dict(phase=4790,local=time.strftime('%F %T'),bytes=size,sha256=hashes,retention='Local replication: inputs and seals, source and failed launch, per-token natural and counterfactual test data, derived scores and annotated atlas. No central submission.'))
    print(len(files),round(size/2**20,2),'MiB',result['total'],'paths OK')
if __name__=='__main__':verify()
