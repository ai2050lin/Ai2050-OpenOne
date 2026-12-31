"""Local preservation. Run after p4773_check.py and p4773_unit.py."""
from p4773_stats import *
import re,subprocess
def main():
    atlas=read(release/'llama.json')
    assert sha(release/atlas['parent']['path'])==atlas['parent']['sha']
    for a in [atlas,read(release/'7212.json')]:
        for f,h in a['evidence'].items():assert sha(R/f)==h,f
    for f in R.glob('*seal.json'):
        for k,h in read(f).items():assert sha(ROOT/k)==h,k
    for stage in ['main','cross','demo','single']:
        for f,h in read(R/stage/'done.json').items():assert sha(R/stage/f)==h
    for doc in [R/'README.md',release/'README.md']:
        for k in re.findall(r'\]\(([^)]+)\)',doc.read_text('utf8')):
            if (doc.parent/k).resolve()!=(R/'final.json').resolve() or 'verify'in sys.argv:assert (doc.parent/k).is_file(),k
    n={f.name:sum(1 for row in f.open(encoding='utf8')) for f in R.glob('*case_results.jsonl')}
    assert sorted(n.values())==[512,512,1248,2496]
    if 'verify'not in sys.argv:
        assert not (R/'final.json').exists()
        rev=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        fs=sorted([*src.glob('p4773*.py'),*release.glob('*.*'),*(q for q in R.rglob('*')if q.is_file()and q.name!='final.json')])
        write(R/'final.json',dict(git=rev,tree='local P4773 scripts; existing changes preserved',seeds=[4772,4773],center='skipped by request',time=time.strftime('%F %T'),run=run,entry='tests/gpt5/result/p4773/README.md',counts=n,retained={'main':'native group discovery, natural sources, interventions','cross, demo':'qualified and unqualified conflict prompts','single':'full-vocabulary unit rescue','cross_initial, cross_initial2':'adapter failure evidence','registry':'nodes, source and response ledgers'},bytes=sum(p.stat().st_size for p in fs),sha256={str(p.relative_to(ROOT)):sha(p)for p in fs}))
    m=read(R/'final.json')
    for k,h in m['sha256'].items():assert sha(ROOT/k)==h,k
    print('verified',len(m['sha256']),m['bytes'])
if __name__=='__main__':main()
