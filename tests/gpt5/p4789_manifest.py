"""Final integrity and local documentation check. Verify does not modify any file."""
from p4789_results import *
def checklinks(p):
    for s in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf8')):
        assert (p.parent/s.split('#')[0]).is_file(),s
if __name__=='__main__':
    for x in [R,atlas]:checklinks(x/'README.md')
    for j in ['verified','seal']:
        for f,h in read(R/(j+'.json')).items():
            if not f.startswith('models'):assert sha(ROOT/f)==h,f
    doc=read(R/'conclusion.json')
    H=R/'hierarchy'
    for root,key in [(ROOT,H/'seal.json'),(H/'glm',H/'glm/done.json')]:
        for f,h in read(key).items():assert sha(root/f)==h
    assert read(H/'conclusion.json')['audit']['source']==sha(H/'glm/done.json')
    assert sum(1 for line in (H/'glm/case_results.jsonl').open(encoding='utf8'))==932
    assert sum(1 for line in (R/'case_results.jsonl').open(encoding='utf8'))==doc['trajectories']==9168
    for tag in MODELS:
        p=R/tag
        for f,h in read(p/'done.json').items():assert sha(p/f)==h
        m=doc['models'][tag]['atlas']
        assert m['source']==sha(p/'done.json')==read(p/'check.json')['raw']
        assert m['shared']==read(old/'bridge'/(tag+'.json'))['groups'][4]
        for suf,n in [('units',len(m['shared'])*2),('cases',660*len(m['shared'])*2),('poly',128),('readout',(330-36)*4)]:
            with (atlas/f'{tag}_{suf}.csv').open(encoding='utf-8-sig')as h:
                lines=list(csv.DictReader(h));assert len(lines)==n
                if suf=='units':assert [int(y['unit'])for y in lines if y['kind']=='shared']==m['shared']
    files=sorted(p for p in [*src.glob('p4789*.py'),*R.rglob('*'),*atlas.rglob('*')]if p.is_file()and p!=R/'final.json')
    hashes={str(f.relative_to(ROOT)):sha(f)for f in files}
    size=sum(f.stat().st_size for f in files)
    if 'verify'in sys.argv:assert hashes==read(R/'final.json')['sha256']
    else:
        assert not (R/'final.json').exists()
        write(R/'final.json',dict(phase=4789,local=time.strftime('%F %T'),offline=True,bytes=size,sha256=hashes,
                retained='permanent offline. Frozen protocol, source, input and model fingerprints, actual answers, per-step scores, traces, audit, annotated atlas and results.'))
    print(len(hashes),'artifacts',round(size/2**20,2),'MiB verified')
