from p4756_panel import *
import subprocess
def finalize():
    check_write(R,512<<20)
    assert len(read(R/'audit.json'))==3
    for f in ('paths.png','atlas.md','README.md','case_results.jsonl','conclusion.json'):assert (R/f).stat().st_size>0
    assert sum(1 for _ in (R/'case_results.jsonl').open('rb'))==6912
    rev=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    files=sorted([*src.glob('p4756*.py'),*(f for f in R.rglob('*') if f.is_file()and f.name!='final.json')])
    write(R/'final.json',dict(run='P4756',time=time.strftime('%F %T'),git=rev,tree='local scripts, pre-existing changes preserved',cases=6912,offline=True,
     entry='p4756_sources.py / p4756_panel.py / p4756_panel.py seal / p4756_run.py serial (fresh output only); p4756_score.py / p4756_detail.py / p4756_overlap.py / p4756_period.py / p4756_audit.py / p4756_report.py / p4756_plot.py / p4756_manifest.py',
     retain={'verified and seal':'files and checkpoint digests','rows and models':'actual input, roles and foil mapping','model folders':'hidden checkpoints, group selection, predicted writes, free and candidate scores, timings and environment','case_results':'outputs by index','atlas':'research readout, no client change'},
     bytes=sum(f.stat().st_size for f in files),sha256={str(f.relative_to(ROOT)):sha(f)for f in files}))
if __name__=='__main__':
    if 'verify'not in sys.argv:finalize()
    manifest=read(R/'final.json')
    for i,(f,h) in enumerate(manifest['sha256'].items()):
        if i%25==0:print(i,len(manifest['sha256']),time.strftime('%T'),flush=True)
        assert sha(ROOT/f)==h,f
    print('verified',len(manifest['sha256']),manifest['bytes'])
