"""Hash every retained per-phase file, verify parent and batch IDs."""
from p4785_stats import *
import re,subprocess
def main():
    for name in ['seal','forecast_seal','causal_seal']:
        for k,h in read(R/(name+'.json')).items():assert sha(ROOT/k)==h,k
    for p in [M,C]:
        for k,h in read(p/'done.json').items():assert sha(p/k)==h,k
    assert set(read(C/'arms.json'))=={'word','code','distance'}
    par=read(release/'llama.json')
    assert sha(release/par['parent']['path'])==par['parent']['sha']
    for k,h in par['evidence'].items():assert sha(R/k)==h,k
    for p in [R/'README.md',release/'README.md']:
        for link in re.findall(r'\]\(([^)]+)\)',p.read_text('utf8')):
            q=(p.parent/link).resolve()
            if q!=(R/'final.json').resolve()or 'verify'in sys.argv:assert q.is_file(),link
    if 'verify'not in sys.argv:
        assert not (R/'final.json').exists()
        rev=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        files=sorted([*src.glob('p4785*.py'),*release.glob('*.*'),*(p for p in R.rglob('*')if p.is_file()and p.name!='final.json')])
        write(R/'final.json',dict(git=rev,tree='local P4785 scripts, atlas and raw results',new=4608,slots=128,branches={k:len(z)for k,z in read(C/'arms.json').items()},run=runID,time=time.strftime('%F %T'),
          seeds=[4772,4785],center='skipped by instruction',entry='tests/gpt5/result/p4785/README.md',
          retained={'main':'calibration','causal':'calibrated prefix and source records','atlas':'fixed native nodes, actual responses and counterexamples'},
          bytes=sum(k.stat().st_size for k in files),sha256={str(k.relative_to(ROOT)):sha(k)for k in files}))
    v=read(R/'final.json')
    for k,h in v['sha256'].items():assert sha(ROOT/k)==h,k
    print(v['run'],len(v['sha256']),v['bytes'])
if __name__=='__main__':main()
