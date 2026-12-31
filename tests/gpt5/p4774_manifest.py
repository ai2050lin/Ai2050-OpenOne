"""Seal the local study and check integrity without GPU."""
from p4774_stats import *
import re,subprocess
def main():
    atlas=read(release/'llama.json')
    assert sha(release/atlas['parent']['path'])==atlas['parent']['sha']
    for f,h in atlas['evidence'].items():assert sha(R/f)==h,f
    for f in R.glob('*seal.json'):
        for k,h in read(f).items():assert sha(ROOT/k)==h,k
    for stage in ['main','select']:
        for f,h in read(R/stage/'done.json').items():assert sha(R/stage/f)==h
    for doc in [R/'README.md',release/'README.md']:
        for k in re.findall(r'\]\(([^)]+)\)',doc.read_text('utf8')):
            if (doc.parent/k).resolve()!=(R/'final.json').resolve()or'verify'in sys.argv:assert (doc.parent/k).is_file(),k
    n={f.name:sum(1 for row in f.open(encoding='utf8'))for f in R.glob('*case_results.jsonl')}
    assert sorted(n.values())==[1152,2560]
    if 'verify'not in sys.argv:
        assert not (R/'final.json').exists()
        rev=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        fs=sorted([*src.glob('p4774*.py'),*release.glob('*.*'),*(q for q in R.rglob('*')if q.is_file()and q.name!='final.json')])
        write(R/'final.json',dict(git=rev,tree='local P4774 scripts; previous work preserved',seeds=[4772,4774],center='skipped by request',time=time.strftime('%F %T'),run=run,entry='tests/gpt5/result/p4774/README.md',counts=n,retained={'main':'head discovery and cue controls, unit knockout, rescue','select':'two-clause crossed selection','registry':'source, activation and output graph with counterexamples'},bytes=sum(p.stat().st_size for p in fs),sha256={str(p.relative_to(ROOT)):sha(p)for p in fs}))
    m=read(R/'final.json')
    for k,h in m['sha256'].items():assert sha(ROOT/k)==h,k
    print('verified',len(m['sha256']),m['bytes'])
if __name__=='__main__':main()
