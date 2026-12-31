from p4769_stats import *
from p4769_lookup import lookup
import subprocess
def audit():
    z=read(R/'conclusion.json');atlas=read(release/'llama.json')
    for path in R.glob('*seal*.json'):
        for k,h in read(path).items():assert sha(ROOT/k)==h,k
    for p in [M,G,R/'calib']:
        for k,h in read(p/'done.json').items():assert sha(p/k)==h,k
    for k,h in atlas['evidence'].items():assert sha(R/k)==h
    assert sha(base/'p4768/llama.json')==atlas['parent']['sha']
    assert read(prior68/'verified.json')==read(R/'verified.json')
    assert set(r['obj']for r in rows[:N]).isdisjoint(set(obj))
    ranks=np.load(M/'ranks.npz')
    assert np.argsort(-ranks['scores'],axis=1)[:,:8].tolist()==groups[:4]
    assert len(groups[8])==30 and set.intersection(*map(set,groups[:3]))=={12529}
    other=read(R/'calib_input.json')
    for panel,items,seq,root,stride in [('primary',rr,doc['seq'][N:],M,21),('calibration',other['rows'],other['seq'],R/'calib',16)]:
        a=np.load(root/'scores.npz');n=len(items);top=a['top'];nat=np.load(root/'natural.npz')['top']
        assert (top[:,0]==top[:,1]).all()and (top[:,0,0]==nat[:,0]).all()
        au=read(root/'audit.json');assert not au['bad']
        srcdata=np.load(root/'source.npz')
        assert np.allclose(srcdata['mass'].sum(1),1,atol=1e-5)
        v=srcdata['donor'].reshape(n,4,2)
        for i,r in enumerate(items):
            if r['mode']!='pair':continue
            assert sorted(seq[i])==sorted(seq[i//stride*stride+(8*r["frame"] if stride==21 else 0)]) and seq[i][-1]==25
            for k,j in enumerate(v[i,0]//4):
                assert items[j]['obj']==r['obj'] and items[j]['active']==(r['active']^k) and items[j]['far']!=r['far']
        for fi in range(2):
            ii=np.arange(n).reshape(64,stride)[:,fi*8:fi*8+8:2].ravel()
            m=a['m'][::4];d=(m[ii+1]-m[ii]).mean(0)
            val=z[['instruction','follow'][fi]] if panel=='primary'else z['calibration'][['aligned','reversed'][fi]]
            assert np.isclose(d[0]-d[2],val['listRole'][0],atol=3e-6)
            for act in [0,1]:assert int((nat[:,0].reshape(n,4)[ii+act,:3]==[220,16,13]).all(1).sum())==val['numbered'][act]
    tr=read(G/'held.json');assert len(tr)==1856
    assert not read(G/'check.json')['errors']
    assert sum(r['arm']=='clean' for r in tr)==832
    assert all(len(r['ids'])==len(r['z'])and 1<=len(r['ids'])<=6 for r in tr)
    assert len({(x['pos'],x['arm'])for x in tr})==1856
    assert all(len(x['local'])==len(x['ids'])for x in tr if x['arm']=='clean')
    seen=set()
    with (R/'case_results.jsonl').open(encoding='utf8')as fp:
        for x in map(json.loads,fp):
            p=x['panel'];j=x['row'];assert (p,j)not in seen;seen.add((p,j))
            assert x['ids']==(doc if p=='primary'else other)['seq'][j]
    assert len(seen)==2784
    for k,label in [('clean',3363),('off3',3224),('ctrl3',3363),('union',3224),('stageBack',3363)]:
        ex=lookup(641,k,3,'calibration');assert ex['out']['top'][0]==label
    assert read(R/'classes.json')['aligned']['city']['byArm']['off3']['onPathFoil']==12
    for p in [R/'README.md',release/'README.md']:
        for z in re.findall(r'\]\(([^)]+)\)',p.read_text('utf8')):
            if not z.endswith('final.json'):assert (p.parent/z.split('#')[0]).is_file(),z
if __name__=='__main__':
    audit()
    if not 'verify'in sys.argv:
        assert not(R/'final.json').exists()
        rev=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        fs=sorted([*src.glob('p4769*.py'),*release.glob('*.*'),*(q for q in R.rglob('*')if q.is_file()and q.name!='final.json')])
        write(R/'final.json',dict(git=rev,tree='local P4769 scripts; existing changes preserved',seed=4769,center='skipped by request',time=time.strftime('%F %T'),run=read(release/'llama.json')['run'],entry='tests/gpt5/result/p4769/README.md',counts=dict(primary=1760,held=1344,greedyHeld=832,branches=1856,calibration=1024),retained={'main':'source writes, ranks, fixed-history ablations','decode':'greedy IDs, texts, local ablations and z','calib':'post hoc examples with same fixed groups','registry':'versioned group, cases and protocol hashes'},bytes=sum(p.stat().st_size for p in fs),sha256={str(p.relative_to(ROOT)):sha(p)for p in fs}))
    m=read(R/'final.json')
    for k,h in m['sha256'].items():assert sha(ROOT/k)==h
    print('verified',len(m['sha256']),m['bytes'])
