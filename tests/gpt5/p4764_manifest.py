from p4764_atlas import *
import subprocess,re
def finalize():
    check_write(R,512<<20)
    assert not (R/'final.json').exists()
    assert len(read(R/'audit.json'))==3
    for f in ('paths.png','pairs.csv','audit.json','README.md','case_results.jsonl','conclusion.json'):assert (R/f).stat().st_size>0
    assert sum(1 for _ in (R/'qualified'/'case_results.jsonl').open('rb'))==1440
    assert sum(1 for _ in (R/'extension'/'case_results.jsonl').open('rb'))==1280
    assert sum(1 for _ in (R/'case_results.jsonl').open('rb'))==3*N
    for doc in [R/'README.md',*release.glob('*.md')]:
        for link in re.findall(r'\]\(([^)]+)\)',doc.read_text('utf8')):
            if not link.startswith('https:')and link!='final.json' and not link.endswith('/final.json'):
                assert (doc.parent/link.split('#')[0]).is_file(),link
    rev=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    files=sorted([*src.glob('p4764*.py'),src/'native_atlas_lookup.py',*release.glob('*.*'),*(f for f in R.rglob('*') if f.is_file()and f.name!='final.json')])
    write(R/'final.json',dict(run={k:read(release/f'{k}.json')['run']for k in MODELS},extra={a:read(release/'qwen.json')[a]['run']for a in ('extension','qualified')},time=time.strftime('%F %T'),git=rev,
     tree='local P4764 scripts; existing workspace changes preserved',cases=3*N+1280+1440,offlineModelRun=True,center='skipped per user',localReadback=True,
     entry='Frozen inputs only. p4764_sources.py, p4764_panel.py, p4764_panel.py seal (original checkout + original seals); p4764_retry.py qwen, p4764_extension_run.py qwen, p4764_retry.py glm, p4764_retry.py llama, p4764_qualified.py run. CPU replay p4764_score.py, p4764_audit.py, p4764_extension_score.py, p4764_extension_score.py qualified, p4764_checks.py, p4764_publish.py, p4764_plot.py, p4764_manifest.py verify',
     retain={'verified and seal':'source and snapshot hashes','rows and model JSON':'text, inputs, probes, old anchors and controls','per-model dirs':'native states, top token, fixed communities, fixed upstream branches, GPU logs, intervention and audit evidence','case_results':'all conditions by row','native_atlas/p4764':'versioned node cards, edges and links; living index maintained separately','report':'score, figure, audit, reproduction'},
     bytes=sum(f.stat().st_size for f in files),sha256={str(f.relative_to(ROOT)):sha(f)for f in files}))
if __name__=='__main__':
    if 'verify'not in sys.argv:finalize()
    manifest=read(R/'final.json')
    for k in MODELS:
        db=read(release/f'{k}.json')
        assert db['parent']['sha']==sha(base/'p4763'/f'{k}.json')
        assert db['evidence']['report']==sha(R/f'{k}_report.json')
        for folder in ([R,R/'extension',R/'qualified'] if k=='qwen' else [R]):
            assert sha(src/'p4764_retry.py')==read(folder/'retry.json')['code']
            card=db if folder==R else db[folder.name]
            assert sha(folder/k/'scores.npz')==card['evidence']['score']
            assert sha(folder/f'{k}_report.json')==card['evidence']['report']
            for f,h in read(folder/'seal.json').items():assert sha(ROOT/f)==h,f
    for f,h in manifest['sha256'].items():assert sha(ROOT/f)==h,f
    print('verified',len(manifest['sha256']),manifest['bytes'])
