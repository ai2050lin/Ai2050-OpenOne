import p4768_stats as st
st.setup()
from p4768_stats import *
import re,subprocess
def audit():
    report=read(R/'conclusion.json')
    atlas=read(release/'llama.json')
    for path in R.glob('*seal.json'):
        for k,h in read(path).items():assert sha(ROOT/k)==h,k
    for p in [M,G]:
        for k,h in read(p/'done.json').items():assert sha(p/k)==h,k
    for k,h in atlas['evidence'].items():assert sha(R/k)==h
    assert sha(base/'p4767/llama.json')==atlas['parent']['sha']
    assert read(prior67/'verified.json')==read(R/'verified.json')
    assert not set(obj)&set(r['obj']for r in rows[:N])
    assert all(len({(len(v),v[-1])for v in d['seq'][k:k+6]})==1 and d['seq'][k][-1]==25 for k in range(0,len(rows),6))
    assert np.array_equal(f['ids'][:,0],f['ids'][:,1])
    assert np.array_equal(f['ids'][:,0,0],np.load(M/'clean.npz')['ids'][:,0])
    for a in ['format','object']:
        assert np.allclose(f[a+'Attention'].sum(1),1,atol=1e-5)
        assert np.allclose(f[a+'Norm'],f[a+'Norm'][:,:1],atol=1e-5)
    for a,i in [('allBack',slice(0,16)),('ctrlBack',slice(16,32))]:
        assert np.array_equal(f['applied'][:,ix(a),i],f['raw'][:,0,i])
    assert not f['applied'][:,ix('groupBoth'),:16].any()
    assert not f['applied'][:,ix('groupCtrl'),16:].any()
    for a,match in zip(columns,[partner,idx^1,idx//6*6+(idx%6+2)%6]):
        assert np.array_equal(f[a+'Id'],win[match,0])
        y=f[a+'Gap'][:,0]
        assert (y>=-1e-4).all()and not y[win[:,0]==win[match,0]].any()
        assert np.isclose(report['new'][a]['loss']['fmtCut'][0],ci(y-f[a+'Gap'][:,ix('fmtCut')],held[match[held]!=held])[0])
    for a in arms:assert int((win[held,0]!=win[held,ix(a)]).sum())==report['new']['arms'][a]['flips']
    pred=np.load(M/'prediction.npz')
    t=np.load(M/'train.npz');teach=np.c_[t['z'],t['gap'],t['sp']]
    mu=teach.mean(0)
    for j in range(3):
        k=0
        for x in np.load(M/'inputs.npz')['x'+str(j)]:
            x=x-x[:N].mean(0);x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-7)
            k=k+x@x[:N].T/3
        assert np.array_equal(k[N:].argmax(1),pred['near'][j])
        assert np.allclose(pred['pred'][j],mu+k[N:]@np.linalg.solve(k[:N].astype(float)+np.eye(N)*.12,teach-mu))
    seen=set();cnt=0;changed=0
    with (R/'case_results.jsonl').open(encoding='utf8')as fp:
        for r in map(json.loads,fp):
            j=r['row'];assert j not in seen and d['seq'][j]==r['ids'];seen.add(j)
            if 'held'in r and r['decode']:
                cnt+=1
                for a,v in r['decode'].items():assert v['ids'][0]==win[j-N,ix(a)]and 1<=len(v['ids'])<=8
                changed+=r['decode']['clean']['ids']!=r['decode']['cutBoth']['ids']
    assert len(seen)==3456 and cnt==384 and changed==report['decode']['all']['cutBoth']['changed']
    from p4768_lookup import lookup
    assert lookup(1677,'allBack')['case']['held']==525
    for p in [R/'README.md',release/'README.md']:
        for z in re.findall(r'\]\(([^)]+)\)',p.read_text('utf8')):
            if not z.endswith('final.json'):assert (p.parent/z.split('#')[0]).is_file(),z
if __name__=='__main__':
    audit()
    if not 'verify'in sys.argv:
        assert not(R/'final.json').exists()
        rev=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        fs=sorted([*src.glob('p4768*.py'),*release.glob('*.*'),*(q for q in R.rglob('*')if q.is_file()and q.name!='final.json')])
        write(R/'final.json',dict(git=rev,tree='local P4768 scripts; existing changes preserved',seed=4768,center='skipped by request',time=time.strftime('%F %T'),run=read(release/'llama.json')['run'],entry='tests/gpt5/result/p4768/README.md',counts=dict(prompts=3456,held=2304,greedyHeld=384,distinctHeldBranches=1536,trainingNeighbors=357),retained={'main':'native sources, early inputs, precommitted forecasts, ablations','decode':'greedy IDs and strings, exclusions and predictions','registry':'versioned group, cases and protocol hashes'},bytes=sum(p.stat().st_size for p in fs),sha256={str(p.relative_to(ROOT)):sha(p)for p in fs}))
    m=read(R/'final.json')
    for k,h in m['sha256'].items():assert sha(ROOT/k)==h
    print('verified',len(m['sha256']),m['bytes'])
