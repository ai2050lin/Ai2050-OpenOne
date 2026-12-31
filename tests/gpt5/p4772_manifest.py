from p4772_stats import *
import subprocess,re
def audit():
    for p in R.glob('*seal.json'):
        for k,h in read(p).items():assert sha(ROOT/k)==h,k
    L=read(M/'lock.json');ids=L['units']
    assert sha(M/'part0.npz')==L['source']
    train=np.load(M/'part0.npz');rank=train['country'].min(0)
    assert [int(k)for k in np.argsort(-rank)if k not in [11873,1978,3359,3024]][:8]==L['pos']
    assert L['heads'][0][1]==13 and train['rank30'].argmax()==L['heads'][1][1]
    assert abs(train['direct'][:12,[11873,1978]]-np.load(base/'p4771/directions.npy')[tok[:12]]).max()<.00001
    for stage in ['main','transfer']:
        prefix=''if stage=='main'else 'transfer_'
        root=R/stage
        for k,h in read(root/'done.json').items():assert sha(root/k)==h
        atlas=read(release/(prefix+'llama.json'));arms=atlas['arms'];j=arms.index
        assert sha(release/atlas['parent']['path'])==atlas['parent']['sha']
        for k,h in atlas['evidence'].items():assert sha(R/k)==h
        with (R/(prefix+'case_results.jsonl')).open(encoding='utf8')as fp:rows=list(map(json.loads,fp))
        assert len(rows)==(3200 if not prefix else 640)
        for i,r in enumerate(rows):
            assert r['row']==i and r['index']==i%640
            if r['frame']=='category':continue
            v=r['ids'];a=rows[i^1]['ids'];b=rows[i^3]['ids']
            assert sorted(v)==sorted(a)and v[-2:]==a[-2:] and len(v)==len(b)
            assert sum(x!=y for x,y in zip(v,a))==4 and sum(x!=y for x,y in zip(v,b))==1
        for start in range(0,len(rows),640):
            v=np.load(root/f'part{start}.npz')
            assert abs(v['proj'].sum(1)/v['preRMS']-np.c_[v['gate'],v['up']]).max()<.001
            for b in ['23','30']:
                assert abs(v['mass'+b].sum(2)-1).max()<.0001
                assert abs(v['p'+b].sum((1,2))-v['proj'][:,1+2*int(b)]).max()<.001
            if not prefix and not start:continue
            assert not len(v['changed']) and v['maxerr']<.03
            assert np.array_equal(v['ids'][:,0],v['ids'][:,1]) and np.array_equal(v['ids'][:,0,0],v['natural_ids'][:,0])
            assert np.array_equal(v['ids'][:,:,0],np.array([r['winners']for r in rows[start:start+640]]))
            z,g,u=[v[k]for k in ['branchZ','branchGate','branchUp']]
            assert abs(g/(1+np.exp(-g))*u-z).max()<.001
            y=v['option']*v['rms'][:,:,None];D=v['direct']
            assert abs(D-train['direct'][:,ids]).max()<.00001
            pos=list(range(2,10));neg=[0];pair=neg+pos
            for k,h in [('pos',pos),('pair',pair),('u11873',neg),('u1978',[1]),('backPair',[1,19])]+([('singlePos',[2]),('singleOpposed',[0,2])]if prefix else []):
                assert abs(y[:,0]-y[:,j(k)]-z[0][:,h]@D[:,h].T).max()<.001
            for k in ['h23','h30','joint','all23','all30','allJoint']:
                for suffix,cols in [('neg',neg),('pos',pos),('pair',pair),('ctl',[18,*range(10,18)])]:
                    delta=(z[0]-z[j(k)])[:,cols]@D[:,cols].T
                    assert abs(y[:,j(k+'_'+suffix)]-y[:,j(k)]-delta).max()<.001
    assert lookup(640)['top'][0][0]==3224 and lookup(641)['top'][0][0]==7140
    for p in [R/'README.md',release/'README.md']:
        for z in re.findall(r'\]\(([^)]+)\)',p.read_text('utf8')):
            if not z.endswith('final.json'):assert (p.parent/z.split('#')[0]).is_file(),z
if __name__=='__main__':
    audit()
    if not 'verify'in sys.argv:
        assert not(R/'final.json').exists()
        rev=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        fs=sorted([*src.glob('p4772*.py'),*release.glob('*.*'),*(q for q in R.rglob('*')if q.is_file()and q.name!='final.json')])
        write(R/'final.json',dict(git=rev,tree='local P4772 scripts; existing changes preserved',seed=4772,center='skipped by request',time=time.strftime('%F %T'),run=read(release/'llama.json')['run'],entry='tests/gpt5/result/p4772/README.md',counts=dict(primary=3200,held=2560,transfer=640),retained={'main':'full discovery scores, held conditional head and group tests','transfer':'new X/Y cues and unit interaction','registry':'native B31 and head routes'},bytes=sum(p.stat().st_size for p in fs),sha256={str(p.relative_to(ROOT)):sha(p)for p in fs}))
    m=read(R/'final.json')
    for k,h in m['sha256'].items():assert sha(ROOT/k)==h
    print('verified',len(m['sha256']),m['bytes'])
