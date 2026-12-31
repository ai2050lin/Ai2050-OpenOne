from p4762_atlas import *
import subprocess,re
def finalize():
    check_write(R,512<<20)
    assert not (R/'final.json').exists()
    assert len(read(R/'audit.json'))==3
    for f in ('paths.png','README.md','case_results.jsonl','conclusion.json'):assert (R/f).stat().st_size>0
    assert sum(1 for _ in (R/'case_results.jsonl').open('rb'))==3*N
    for doc in [base/'README.md',R/'README.md',*release.glob('*.md')]:
        for link in re.findall(r'\]\(([^)]+)\)',doc.read_text('utf8')):
            if not link.startswith('https:')and link!='final.json' and not link.endswith('/final.json'):
                assert (doc.parent/link.split('#')[0]).is_file(),link
    rev=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    files=sorted([*src.glob('p4762*.py'),*release.glob('*.*'),*(f for f in R.rglob('*') if f.is_file()and f.name!='final.json')])
    write(R/'final.json',dict(run={k:read(release/f'{k}.json')['run']for k in MODELS},time=time.strftime('%F %T'),git=rev,
     tree='local P4762 scripts; existing workspace changes preserved',cases=3*N,offlineModelRun=True,center='skipped per user',localReadback=True,
     entry='p4762_sources.py / p4762_panel.py / p4762_panel.py seal / p4762_run.py serial (fresh output only); p4762_score.py / p4762_atlas.py / p4762_cards.py / p4762_audit.py / p4762_plot.py / p4762_manifest.py',
     retain={'verified and seal':'source and snapshot hashes','rows and model JSON':'text, inputs, probes, old anchors and controls','per-model dirs':'native states, top token, top16, community freeze, GPU logs, intervention and audit evidence','case_results':'all conditions by row','native_atlas/p4762':'versioned node cards, edges and links; living index maintained separately','report':'score, figure, audit, reproduction'},
     bytes=sum(f.stat().st_size for f in files),sha256={str(f.relative_to(ROOT)):sha(f)for f in files}))
if __name__=='__main__':
    if 'verify'not in sys.argv:finalize()
    manifest=read(R/'final.json')
    for f,h in manifest['sha256'].items():assert sha(ROOT/f)==h,f
    print('verified',len(manifest['sha256']),manifest['bytes'])
