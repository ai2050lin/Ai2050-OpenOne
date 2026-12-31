from p4763_atlas import *
import subprocess,re
def finalize():
    check_write(R,512<<20)
    assert not (R/'final.json').exists()
    assert len(read(R/'audit.json'))==3
    for f in ('paths.png','units.png','examples.md','examples.json','README.md','case_results.jsonl','conclusion.json'):assert (R/f).stat().st_size>0
    assert sum(1 for _ in (R/'case_results.jsonl').open('rb'))==3*N
    for doc in [R/'README.md',*release.glob('*.md')]:
        for link in re.findall(r'\]\(([^)]+)\)',doc.read_text('utf8')):
            if not link.startswith('https:')and link!='final.json' and not link.endswith('/final.json'):
                assert (doc.parent/link.split('#')[0]).is_file(),link
    rev=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    files=sorted([*src.glob('p4763*.py'),src/'native_atlas_lookup.py',*release.glob('*.*'),*(f for f in R.rglob('*') if f.is_file()and f.name!='final.json')])
    write(R/'final.json',dict(run={k:read(release/f'{k}.json')['run']for k in MODELS},time=time.strftime('%F %T'),git=rev,
     tree='local P4763 scripts; existing workspace changes preserved',cases=3*N,offlineModelRun=True,center='skipped per user',localReadback=True,
     entry='p4763_panel.py verify / p4763_panel.py panel / p4763_panel.py seal / p4763_run.py serial (fresh output only); p4763_forecast.py / p4763_score.py / p4763_atlas.py / p4763_examples.py / p4763_audit.py / p4763_plot.py / p4763_manifest.py',
     retain={'verified and seal':'source and snapshot hashes','rows and model JSON':'text, inputs, probes, old anchors and controls','per-model dirs':'native states, top token, fixed communities, head selection, hs forecast data, GPU logs, intervention and audit evidence','case_results':'all conditions by row','native_atlas/p4763':'versioned node cards, edges and links; living index maintained separately','report':'score, figure, audit, reproduction'},
     bytes=sum(f.stat().st_size for f in files),sha256={str(f.relative_to(ROOT)):sha(f)for f in files}))
if __name__=='__main__':
    if 'verify'not in sys.argv:finalize()
    manifest=read(R/'final.json')
    for k in MODELS:
        db=read(release/f'{k}.json')
        assert db['parent']['sha']==sha(base/'p4762'/f'{k}.json')
        assert db['evidence']['report']==sha(R/f'{k}_report.json')
        assert db['evidence']['predictions']==sha(R/f'{k}_forecast.npz')
    for f,h in manifest['sha256'].items():assert sha(ROOT/f)==h,f
    print('verified',len(manifest['sha256']),manifest['bytes'])
