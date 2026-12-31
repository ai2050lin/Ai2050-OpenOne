from p4760_panel import *
import subprocess
def finalize():
    check_write(R,512<<20)
    assert len(read(R/'audit.json'))==3
    for f in ('paths.png','layers.png','families.md','atlas.md','README.md','case_results.jsonl','conclusion.json'):assert (R/f).stat().st_size>0
    assert sum(1 for _ in (R/'case_results.jsonl').open('rb'))==576
    rev=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    files=sorted([*src.glob('p4760*.py'),*(f for f in R.rglob('*') if f.is_file()and f.name!='final.json')])
    write(R/'final.json',dict(run='P4760',time=time.strftime('%F %T'),git=rev,tree='local scripts, pre-existing changes preserved',cases=576,offline=True,
     entry='p4760_sources.py / p4760_panel.py / p4760_panel.py seal / p4760_run.py serial (fresh output only); p4760_score.py / p4760_blind.py prepare / p4760_review.py / p4760_cases.py / p4760_audit.py / p4760_extra.py / p4760_compare.py / p4760_report.py / p4760_plot.py / p4760_manifest.py',
     retain={'verified and seal':'files and checkpoint digests','rows and models':'actual input, roles and foil mapping','model folders':'hidden checkpoints, early target writes, four-cell edge interventions, response norms, free and candidate scores, timings and environment','case_results':'outputs by index','atlas':'research readout, no client change'},
     bytes=sum(f.stat().st_size for f in files),sha256={str(f.relative_to(ROOT)):sha(f)for f in files}))
if __name__=='__main__':
    if 'verify'not in sys.argv:finalize()
    manifest=read(R/'final.json')
    for i,(f,h) in enumerate(manifest['sha256'].items()):
        if i%25==0:print(i,len(manifest['sha256']),time.strftime('%T'),flush=True)
        assert sha(ROOT/f)==h,f
    print('verified',len(manifest['sha256']),manifest['bytes'])
