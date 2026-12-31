from p4766_sources import *
import subprocess,re
def verify():
    for q in ('seal','llama_seal','extra/seal','history_seal','extend_seal','tail_seal'):
        for f,h in read(R/(q+'.json')).items():assert sha(ROOT/f)==h,f
    assert sha(src/'p4766_retry.py')==read(R/'revision.json')['sha']
    for k in ('qwen','glm','extra/glm','generation','llama','history','tail'):
        for file,h in read(R/k/'done.json').items():assert sha(R/k/file)==h,file
    for k in MODELS:
        db=read(release/f'{k}.json')
        assert db['parent']['sha']==sha(base/'p4765'/f'{k}.json')
        assert db['evidence']['cases']==sha(R/'case_results.jsonl')
        assert db['evidence']['report']==sha(R/('glm_combined.json'if k=='glm'else f'{k}_report.json'))
        assert sorted(read(base/'p4765'/f'{k}.json')['nodes'])==sorted(db['nodes'])
        for file,h in db['evidence']['raw'].items():assert sha(R/file)==h
    for doc in [R/'README.md',*release.glob('*.md')]:
        for link in re.findall(r'\]\(([^)]+)\)',doc.read_text('utf8')):
            if not link.endswith('final.json'):assert (doc.parent/link.split('#')[0]).is_file(),link
    from p4766_lookup import lookup
    for k,u,i in [('llama','B31/U9678',1600),('llama','B30/U1639',450),('glm','B33/U7508',7602),('qwen','B34/U9998',116)]:
        card=lookup(k,u,i);assert card['cases']
    count=collections.Counter()
    with (R/'case_results.jsonl').open(encoding='utf8')as f:
        for r in map(json.loads,f):
            assert r['row']==count[r['model']];count[r['model']]+=1
            if 'generation'in r:count['decodes']+=len(r['generation'])
    assert count==dict(qwen=1920,glm=10752,llama=1720,decodes=552),count
    return count
if __name__=='__main__':
    c=verify()
    if 'verify'not in sys.argv:
        assert not(R/'final.json').exists()
        rev=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        files=sorted([*src.glob('p4766*.py'),*release.glob('*.*'),*(f for f in R.rglob('*') if f.is_file()and f.name!='final.json')])
        write(R/'final.json',dict(run={k:read(release/f'{k}.json')['run']for k in MODELS},seed=4766,time=time.strftime('%F %T'),git=rev,
            tree='local P4766 scripts; existing changes preserved',counts=c,offlineModelRun=True,center='skipped per user',localReadback=True,
            entry='tests/gpt5/result/p4766/README.md',retain={'verified and seals':'source and snapshot hashes','rows and model JSON':'text, inputs, old anchors and controls','per-model dirs':'native products, competition, matched interventions, measured KV histories, failure and retry records','case_results':'all arms, continuation and stopping flags by row','native_atlas/p4766':'versioned node cards; living index separate','report':'scores, figure, audit, reproduction'},
            bytes=sum(f.stat().st_size for f in files),sha256={str(f.relative_to(ROOT)):sha(f)for f in files}))
    m=read(R/'final.json')
    for f,h in m['sha256'].items():assert sha(ROOT/f)==h,f
    print('verified',len(m['sha256']),m['bytes'],c)
