from p4767_score import *
import subprocess,re
G=R/'decode'
B=R/'bridge'
def audit():
    f=read(R/'conclusion.json');atlas=read(release/'llama.json')
    for path in R.glob('*seal.json'):
        for k,h in read(path).items():assert sha(ROOT/k)==h,k
    for p in ['main','bridge','decode']:
        for k,h in read(R/p/'done.json').items():assert sha(R/p/k)==h,k
    assert sha(base/'p4766/llama.json')==atlas['parent']['sha']
    for k,name in [('cases','case_results.jsonl'),('summary','conclusion.json'),('source','bridge/sources.npz')]:assert sha(R/name)==atlas['evidence'][k]
    assert not set(q['concept'] for q in rows[:D])&set(obj.tolist())
    assert np.allclose(c['applied'][:,arms.index('hs14')],pred['pred'][3,:,4:6],rtol=1e-6)
    assert (c['applied'][:,2]==0).all()
    assert np.max(abs(c['energy'][:,0]-c['energy'][:,1]))<.0002
    assert np.array_equal(c['ids'][:,0],c['ids'][:,6])
    assert np.allclose(c['gap'],np.where(c['ids'][:,:,0]==220,c['logit'][:,:,0]-c['logit'][:,:,1],c['gap']))
    fr=np.load(root/'inputs.npz')
    test=fit([fr['x'+str(j)]for j in range(3)],seq,dict(np.load(root/'train.npz')))
    for k in test:assert np.allclose(test[k],pred[k],atol=1e-6),k
    seen=set();dec=0
    with (R/'case_results.jsonl').open(encoding='utf8')as fp:
        for r in map(json.loads,fp):
            j=r['row'];assert j not in seen and d['seq'][j]==r['ids']
            seen.add(j)
            if 'held'in r:
                y=r['held']
                if r['decode']:
                    dec+=1
                    for name,a in r['decode'].items():assert a['ids'][0]==r['arms'][name][0]and 1<=len(a['ids'])<=8
    assert len(seen)==2304 and dec==384
    assert len(read(G/'held.json'))==449
    assert sum(r['text'].startswith(' 1') for r in read(G/'held.json')if 'off'in r['arms'])>=f['decode']['off']['one']
    b=np.load(B/'sources.npz')
    assert np.allclose(b['prob'].sum(1),1,atol=1e-5)
    assert f['bridge']['identicalPrefix']==sum(seq[D+i][:-1]==seq[D+i+1][:-1]for i in range(0,n,2))
    from p4767_lookup import lookup
    assert lookup(732)['case']['held']==444
    for p in [R/'README.md',release/'README.md']:
        for z in re.findall(r'\]\(([^)]+)\)',p.read_text('utf8')):
            if not z.endswith('final.json'):assert (p.parent/z.split('#')[0]).is_file(),z
if __name__=='__main__':
    audit()
    if not 'verify'in sys.argv:
        assert not(R/'final.json').exists()
        rev=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        fs=sorted([*src.glob('p4767*.py'),*release.glob('*.*'),*(q for q in R.rglob('*')if q.is_file()and q.name!='final.json')])
        write(R/'final.json',dict(git=rev,tree='local P4767 scripts; existing changes preserved',seed=4767,center='skipped by request',time=time.strftime('%F %T'),run=read(release/'llama.json')['run'],entry='tests/gpt5/result/p4767/README.md',counts=dict(prompts=2304,held=1536,greedyHeld=384,distinctHeldBranches=449,trainingNeighbors=163),retained={'main':'native sources, early inputs, precommitted forecasts, ablations','bridge':'masked native read path','decode':'greedy IDs and strings, exclusions and predictions','registry':'versioned group, cases and protocol hashes'},bytes=sum(p.stat().st_size for p in fs),sha256={str(p.relative_to(ROOT)):sha(p)for p in fs}))
    m=read(R/'final.json')
    for k,h in m['sha256'].items():assert sha(ROOT/k)==h
    print('verified',len(m['sha256']),m['bytes'])
