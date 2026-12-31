"""Finalize the offline replicate package. 'verify' checks all hashes and the native ledger."""
from p4787_stats import *
def files():
    return sorted(f for f in [*src.glob('p4787_*.py'),*R.rglob('*'),*atlas.rglob('*')]if f.is_file() and f!=R/'final.json')
def links(f):
    for v in re.findall(r'\]\(([^)]*)\)',f.read_text('utf8')):
        assert (f.parent/v.split('#')[0]).is_file(),(f,v)
if __name__=='__main__':
    for path in [R/'README.md',atlas/'README.md']:links(path)
    aud=read(R/'audit.json')
    for n in ('seal','repair'):
        for f,h in read(R/(n+'.json')).items(): assert sha(ROOT/f)==h
    for f,h in read(R/'verified.json').items():
        if not f.startswith('models'):assert sha(ROOT/f)==h
    assert sum(1 for x in (R/'case_results.jsonl').open(encoding='utf8'))==sum(v['n']for v in aud.values())
    assert set(aud)==set(MODELS)
    for tag in MODELS:
        p=R/tag;meta=read(atlas/f'{tag}.json')
        assert aud[tag]['hash']==meta['raw']==sha(p/'done.json')
        assert aud[tag]['group']==meta['lock']==sha(p/'lock.npz')
        for name,h in read(p/'done.json').items():assert sha(p/name)==h
        units=list(csv.DictReader((atlas/f'{tag}_units.csv').open(encoding='utf-8-sig')))
        assert len(units)==3*2*(64*2+24)
        for r in units:
            if r['role']=='groups':
                assert meta['groups'][tasks.index(r['task'])][int(r['rank'])-1]==int(r['unit'])
        events=list(csv.DictReader((atlas/f'{tag}_events.csv').open(encoding='utf-8-sig')))
        assert set(int(e['row'])for e in events)==set(read(p/'stats.json')['all']['eligible'])
        assert int(read(p/'timing.json')[-1]['n'])==len(events)
    c=read(R/'conclusion.json')
    hashes={str(f.relative_to(ROOT)):sha(f)for f in files()}
    if 'verify'in sys.argv:
        assert read(R/'final.json')['sha256']==hashes
    else:
        assert not (R/'final.json').exists()
        write(R/'final.json',dict(phase=4787,local=time.strftime('%F %T'),offline=True,retention='permanent local evidence and reproducible analysis',
          raw='per model plan, lock, trace, outputs, dose, progress, audit, done. aborted_qwen contains failed attempt only.',
          protocol='panel, tokenizer sequences, verified, seal, repair, power, protocol, scripts',
          analysis='case_results, stats, donors, changes, contrasts, review, timing, common, audit, atlas, report, plot and conclusion',sha256=hashes))
    print('Verified',len(hashes),'files,',round(sum(f.stat().st_size for f in files())/2**20,2),'MiB excluding weights.')
