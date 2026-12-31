"""Seal evidence and verify local readback, including the antecedent atlas."""
from p4776_stats import *
import re,subprocess
def main():
    for k,h in read(R/'seal.json').items():assert sha(ROOT/k)==h,k
    for k,h in read(M/'done.json').items():assert sha(M/k)==h,k
    atlas=read(release/'llama.json')
    assert sha(release/atlas['parent']['path'])==atlas['parent']['sha']
    for k,h in atlas['evidence'].items():assert sha(R/k)==h,k
    for path in [R/'README.md',release/'README.md']:
        for k in re.findall(r'\]\(([^)]+)\)',path.read_text('utf8')):
            f=(path.parent/k).resolve()
            if f!=(R/'final.json').resolve() or 'verify' in sys.argv:assert f.is_file(),k
    n=sum(1 for _ in (R/'case_results.jsonl').open(encoding='utf8'));assert n==2688
    if 'verify' not in sys.argv:
        assert not (R/'final.json').exists()
        rev=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        files=sorted([*src.glob('p4776*.py'),*release.glob('*.*'),*(p for p in R.rglob('*')if p.is_file()and p.name!='final.json')])
        write(R/'final.json',dict(git=rev,tree='local P4776 scripts and atlas; prior work preserved',n=n,run=run,time=time.strftime('%F %T'),seeds=[4772,4776],center='skipped by request',entry='tests/gpt5/result/p4776/README.md',retained={'main':'natural field, locked discovery, held interventions','atlas':'native writer census, residual decomposition and edge measurements'},bytes=sum(k.stat().st_size for k in files),sha256={str(k.relative_to(ROOT)):sha(k)for k in files}))
    v=read(R/'final.json')
    for k,h in v['sha256'].items():assert sha(ROOT/k)==h,k
    print(v['run'],v['n'],len(v['sha256']),v['bytes'])
if __name__=='__main__':main()
