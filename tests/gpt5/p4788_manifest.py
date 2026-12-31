"""Seal and verify local evidence. Never overwrite the first manifest."""
from p4788_stats import *
def inventory():
    return sorted(p for p in [*src.glob('p4788*.py'),*R.rglob('*'),*atlas.rglob('*')] if p.is_file()and p!=R/'final.json')
def links(p):
    for x in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf8')):
        assert (p.parent/x.split('#')[0]).is_file(),(p,x)
if __name__=='__main__':
    links(R/'README.md');links(atlas/'README.md')
    for name in ['verified','seal']:
        for file,h in read(R/(name+'.json')).items():
            if not file.startswith('models'):assert sha(ROOT/file)==h,file
    audit=read(R/'audit.json')
    b=R/'bridge'
    for file,h in read(b/'lock.json').items():assert sha(ROOT/file)==h,file
    assert sum(1 for x in (R/'case_results.jsonl').open(encoding='utf8'))==3*5058
    assert read(R/'conclusion.json')['phase']==4788
    for tag in MODELS:
        p=R/tag;meta=read(atlas/f'{tag}.json')
        assert meta['raw']==audit[tag]['raw']==sha(p/'done.json')
        assert meta['plan']==audit[tag]['run']==sha(p/'plan.json')
        assert meta['lock']==audit[tag]['groups']==sha(p/'lock.npz')
        for name,h in read(p/'done.json').items():assert sha(p/name)==h,name
        replay=read(b/tag/'summary.json')
        assert replay['raw']==sha(b/tag/'done.json')
        for name,h in read(b/tag/'done.json').items():assert sha(b/tag/name)==h,name
        with (atlas/f'{tag}_replay.csv').open(encoding='utf-8-sig')as h:
            rec=list(csv.DictReader(h))
        assert len(rec)==160*13==len({(r['row'],r['form'],r['arm']) for r in rec})
        assert read(b/(tag+'.json'))['raw']==meta['raw']
        with (atlas/f'{tag}_units.csv').open(encoding='utf-8-sig')as h:
            units=list(csv.DictReader(h))
        assert len(units)==3*3*2*64
        for y in units:
            group=meta[dict(candidate='group',active='control',old='old')[y['group']]][tasks.index(y['task'])]
            assert int(y['unit'])==group[int(y['rank'])-1]
        with (atlas/f'{tag}_tokens.csv').open(encoding='utf-8-sig')as h:
            assert sum(y['step']=='0'for y in csv.DictReader(h))==5058
        with (p/'cases.csv').open(encoding='utf-8-sig')as h:
            assert sum(1 for y in csv.DictReader(h))==5058-369
    files=inventory();sizes=sum(p.stat().st_size for p in files)
    hashes={str(f.relative_to(ROOT)):sha(f) for f in files}
    if 'verify' in sys.argv:assert read(R/'final.json')['sha256']==hashes
    else:
        assert not (R/'final.json').exists()
        write(R/'final.json',dict(phase=4788,local=time.strftime('%F %T'),offline=True,bytes=sizes,
         retained='permanent. Frozen scripts, protocol and prompts, model provenance, plan and discovery lock, unmodified trajectory and activation samples with dose, audit, derived atlas, analysis and report.',
         sha256=hashes))
    print('verified',len(hashes),'files,',round(sizes/2**20,2),'MiB excluding weights')
