from p4765_atlas import *
import subprocess,re
def finalize():
    check_write(R,512<<20)
    assert not (R/'final.json').exists()
    assert len(read(R/'audit.json'))==3
    for f in ('paths.png','pairs.csv','audit.json','README.md','case_results.jsonl','conclusion.json'):assert (R/f).stat().st_size>0
    assert sum(1 for _ in (R/'case_results.jsonl').open('rb'))==3*N
    for doc in [R/'README.md',*release.glob('*.md')]:
        for link in re.findall(r'\]\(([^)]+)\)',doc.read_text('utf8')):
            if not link.startswith('https:')and link!='final.json' and not link.endswith('/final.json'):
                assert (doc.parent/link.split('#')[0]).is_file(),link
    rev=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    files=sorted([*src.glob('p4765*.py'),src/'native_atlas_lookup.py',*release.glob('*.*'),*(f for f in R.rglob('*') if f.is_file()and f.name!='final.json')])
    write(R/'final.json',dict(run={k:read(release/f'{k}.json')['run']for k in MODELS},actualSeed=4765,planSeedErratum='4764 label carried over in plan.json. Frozen executable seed is 4765',time=time.strftime('%F %T'),git=rev,
     tree='local P4765 scripts; existing workspace changes preserved',cases=3*N,offlineModelRun=True,center='skipped per user',localReadback=True,
     entry='Use frozen rows, model JSON and seals, empty model output dirs only. p4765_run.py qwen then glm then llama. Local CPU p4765_score.py, p4765_follow.py, p4765_audit.py, p4765_space.py score (standalone supplement generated via p4765_space.py build run score), p4765_atlas.py, p4765_plot.py, p4765_manifest.py verify',
     retain={'verified and seal':'source and snapshot hashes','rows and model JSON':'text, inputs, probes, old anchors and controls','per-model dirs':'native states, top token, fixed communities, fixed upstream branches, GPU logs, intervention and audit evidence','case_results':'all conditions by row','native_atlas/p4765':'versioned node cards, edges and links; living index maintained separately','report':'score, figure, audit, reproduction'},
     bytes=sum(f.stat().st_size for f in files),sha256={str(f.relative_to(ROOT)):sha(f)for f in files}))
if __name__=='__main__':
    if 'verify'not in sys.argv:finalize()
    manifest=read(R/'final.json')
    for k in MODELS:
        db=read(release/f'{k}.json')
        assert db['parent']['sha']==sha(base/'p4764'/f'{k}.json')
        assert db['evidence']['report']==sha(R/f'{k}_report.json')
        assert db['evidence']['scores']==sha(R/k/'scores.npz')
        assert db['evidence']['cases']==sha(R/'case_results.jsonl')
        assert db['evidence']['diagnostics']==sha(R/f'{k}_diagnostics.json')
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h,f
    for f,h in read(R/'space/seal.json').items():assert sha(ROOT/f)==h,f
    assert read(release/'llama.json')['space']==read(R/'space/conclusion.json')
    for f,h in manifest['sha256'].items():assert sha(ROOT/f)==h,f
    print('verified',len(manifest['sha256']),manifest['bytes'])
