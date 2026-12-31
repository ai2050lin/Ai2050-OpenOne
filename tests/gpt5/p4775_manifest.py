"""Verify immutable model inputs, local run identities, numeric outputs and atlas releases."""
from p4775_stats import *
import re,subprocess
def main():
    for side in R.glob('*seal.json'):
        for key,h in read(side).items():assert sha(ROOT/key)==h,key
    for folder in [M,R/'cross']:
        for k,h in read(folder/'done.json').items():assert sha(folder/k)==h,k
    atlas=read(release/'llama.json')
    assert sha(release/atlas['parent']['path'])==atlas['parent']['sha']
    for k,h in atlas['evidence'].items():assert sha(R/k)==h,k
    for path in [R/'README.md',release/'README.md']:
        for k in re.findall(r'\]\(([^)]+)\)',path.read_text('utf8')):
            f=(path.parent/k).resolve()
            if f!=(R/'final.json').resolve() or 'verify' in sys.argv:assert f.is_file(),k
    assert sha(M/'part0.npz')==sha(R/'main/part0.npz')
    count={p.name:sum(1 for _ in p.open(encoding='utf8'))for p in R.glob('*case_results.jsonl')}
    assert sorted(count.values())==[1152,5376]
    if 'verify' not in sys.argv:
        assert not (R/'final.json').exists()
        rev=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        files=sorted([*src.glob('p4775*.py'),*release.glob('*.*'),*(p for p in R.rglob('*')if p.is_file()and p.name!='final.json')])
        write(R/'final.json',dict(git=rev,tree='local P4775 scripts and atlas; prior work preserved',counts=count,
            run=run,time=time.strftime('%F %T'),seeds=[4772,4775],center='skipped by request',entry='tests/gpt5/result/p4775/README.md',
            retained={'main':'constructor failure, immutable recovery source','run2':'completed main including recovered discovery part0','cross':'exploratory transfer after recovery protocol v2','atlas':'native B21 B28 B31 measurements and counterexamples'},
            bytes=sum(k.stat().st_size for k in files),sha256={str(k.relative_to(ROOT)):sha(k)for k in files}))
    v=read(R/'final.json')
    for k,h in v['sha256'].items():assert sha(ROOT/k)==h,k
    print(v['run'],v['counts'],len(v['sha256']),v['bytes'])
if __name__=='__main__':main()
