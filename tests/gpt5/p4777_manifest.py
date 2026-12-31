"""Hash every retained per-phase file, verify parent and interrupted batch IDs."""
from p4777_stats import *
import re,subprocess
def main():
    for name in ['pilot/seal','seal','main2_seal','main3_seal']:
        for k,h in read(R/(name+'.json')).items():assert sha(ROOT/k)==h,k
    for p in [M,R/'pilot/main']:
        for k,h in read(p/'done.json').items():assert sha(p/k)==h,k
    assert read(M/'arms.json')==read(R/'main2/arms.json')==read(R/'main/arms.json')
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
        files=sorted([*src.glob('p4777*.py'),*release.glob('*.*'),*(p for p in R.rglob('*')if p.is_file()and p.name!='final.json')])
        write(R/'final.json',dict(git=rev,tree='local P4777 scripts, atlas and raw results',held=1536,pilot=768,run=run,time=time.strftime('%F %T'),
          seeds=[4772,4777],center='skipped by instruction',entry='tests/gpt5/result/p4777/README.md',
          retained={'main':'shadowed prep failure','main2':'verified first batch and post-save low memory stop','main3':'smaller replay batches 384 onwards','pilot':'behavior calibration','atlas':'native writer census and downstream readings'},
          bytes=sum(k.stat().st_size for k in files),sha256={str(k.relative_to(ROOT)):sha(k)for k in files}))
    v=read(R/'final.json')
    for k,h in v['sha256'].items():assert sha(ROOT/k)==h,k
    print(v['run'],len(v['sha256']),v['bytes'])
if __name__=='__main__':main()
