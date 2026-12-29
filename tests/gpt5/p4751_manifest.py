from p4751_panel import *
import subprocess
def verify():
    d=read(R/'final.json')
    for k,v in d['sha256'].items():assert sha(ROOT/k)==v,k
    print('verified',len(d['sha256']),d['bytes'])
def finalize():
    check_write(R,1<<30)
    ident=read(R/'verified.json')
    for k in MODELS:
        for f in MODELS[k].glob('*.safetensors'):
            assert str(f.relative_to(ROOT))in ident or f.relative_to(ROOT).as_posix()in ident or str(f)in ident,f
    files=[*src.glob('p4751*.py'),*(f for f in R.rglob('*')if f.is_file()and f.name!='final.json')]
    files=sorted(files)
    cases=sum(1 for _ in (R/'case_results.jsonl').open(encoding='utf8'))
    assert cases==5952 and (R/'README.md').exists() and (R/'paths.png').exists()
    rev=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    write(R/'final.json',dict(run='P4751',cases=cases,created=time.strftime('%F %T'),git=rev,
        state='working tree, new local scripts; pre-existing edits preserved',offline=True,
        command='p4751_sources.py; p4751_panel.py; p4751_panel.py seal; p4751_run.py serial; p4751_score.py; p4751_extra.py; p4751_diagnose.py; p4751_audit.py; p4751_report.py; p4751_plot.py; p4751_manifest.py',
        retain={'verified.json':'prior assets and checkpoint digests','seal.json':'pre-run code and design','model folders':'BF16 weights evaluated in FP32, early predictors, full head differences, traces, receipts, plans, numeric logs',
        'case_results.jsonl':'one row per input, all conditions indexed by arms.json','tables and model summaries':'derived statistics','README.md':'interpretation'},
        sha256={str(f.relative_to(ROOT)):sha(f) for f in files},bytes=sum(f.stat().st_size for f in files)))
if __name__=='__main__':
    if 'verify'not in sys.argv:finalize()
    verify()
