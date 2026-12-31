"""Local inventory and link/hash read-back."""
from p4786_stats import *
def checklinks(f):
    for rel in re.findall(r'\]\(([^)]+)\)',f.read_text('utf8')):
        assert (f.parent/rel.split('#')[0]).is_file(),(f,rel)
def manifest():
    if 'verify' not in sys.argv:
        summary={}
        with (R/'case_results.jsonl').open('w',encoding='utf8')as f:
            for tag in MODELS:
                summary[tag]=read(R/tag/'stats.json')['summary'][:3]
                for line in (R/tag/'cases.jsonl').read_text('utf8').splitlines():
                    d=json.loads(line)
                    print(json.dumps(dict(model=tag,**d),ensure_ascii=False),file=f)
        write(R/'conclusion.json',dict(phase=4786,local_only=True,models=summary,selection='new, double-hit, second form',
            primary_passes=sum(r['passes']for a in summary.values()for r in a),
            interpretation='跨层类别可读性增强。未确认属性特异因果群或跨名称身份绑定。首词恢复不能计为事实恢复。',report='README.md'))
    assert sum(1 for _ in (R/'case_results.jsonl').open(encoding='utf8'))==len(MODELS)*n
    for key in ['seal','continuation','retry']:
        for file,h in read(R/(key+'.json')).items():assert sha(ROOT/file)==h
    for f in (R/'README.md',atlas/'README.md'):checklinks(f)
    files=[f for f in [*src.glob('p4786*.py'),*R.rglob('*'),*atlas.glob('*')] if f.is_file()and f!=R/'final.json']
    hashes={str(f.relative_to(ROOT)):sha(f) for f in files}
    if 'verify' in sys.argv:
        ref=read(R/'final.json')
        assert hashes==ref['sha256'],set(hashes)^set(ref['sha256'])
    else:
        write(R/'final.json',dict(phase=4786,when=time.strftime('%F %T'),offline=True,archive=False,
          recovery='README.md',sha256=hashes,roles={'*.py':'reproduction','*.npy,*.npz':'layer and logit data','*.json,*.jsonl,*.csv':'evidence, masks and provenance','*.md,*.png':'report, protocol and interpretation','*.log':'runtime audit incl. aborted continuation'}))
    print(len(files),sum(f.stat().st_size for f in files))
if __name__=='__main__':manifest()
