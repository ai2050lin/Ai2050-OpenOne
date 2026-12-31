from p4770_stats import *
from p4770_lookup import lookup
import re,subprocess
def audit():
    for path in R.glob('*seal*.json'):
        for k,h in read(path).items():assert sha(ROOT/k)==h,k
    for p in [M,R/'cross']:
        for k,h in read(p/'done.json').items():assert sha(p/k)==h,k
    for k in ['llama','cross']:
        atlas=read(release/(k+'.json'))
        for path,h in atlas['evidence'].items():assert sha(R/path)==h
    assert sha(base/'p4769/llama.json')==read(release/'llama.json')['parent']['sha']
    assert sha(release/'llama.json')==read(release/'cross.json')['parent']
    assert read(prior69/'verified.json')==read(R/'verified.json')
    assert set(r['obj']for r in rows[:640]).isdisjoint(set(obj))
    extra=read(R/'cross_input.json')
    names=[set(r['word']for r in items)for items in [rows[:640],rr,extra['rows']]]
    assert [len(g)for g in names]==[32,160,64] and len(set.union(*names))==256
    lock=read(M/'lock.json')
    assert lock['source']==sha(M/'part0.npz')
    H=np.load(M/'part0.npz')['heads']
    for k,(j,h,peer) in enumerate(lock['heads']):
        score=H[:,k,0].copy()
        for c,l,_ in lock['heads'][:k]:score[c,l]=-1
        assert score[j,h]==score.max()
        delta=abs(H[j,k,1]-H[j,k,1,h]);delta[h]=np.inf
        assert int(delta.argmin())==peer
    D=np.load(release/'directions.npy')
    assert D.shape==(128256,8) and D[:,6].argmax()==3224
    for stage,items,seq,case,arms,size in [(M,rows,doc['seq'],'case_results.jsonl',lock['arms'],640),(R/'cross',extra['rows'],extra['seq'],'cross_cases.jsonl',read(R/'cross/arms.json'),512)]:
        with (R/case).open(encoding='utf8')as fp:allrows=list(map(json.loads,fp))
        assert len(allrows)==len(items)==len(seq)
        for row in range(0,len(items),size):
            a=np.load(stage/f'part{row}.npz')
            for t,v in enumerate(allrows[row:row+size]):
                assert v['row']==row+t and v['inputIds']==seq[row+t] and v['text']==items[row+t]['text'] and v['index']==t
            assert abs(a['proj'].sum(1)/a['preRMS']-np.c_[a['gate'],a['up']]).max()<.001
            idx=[a['units'].tolist().index(n)for n in G8]
            assert abs(a['gate']/(1+np.exp(-a['gate']))*a['up']-a['z'][:,idx]).max()<.0001
            if stage==M and row==0:continue
            assert not len(a['changed']) and a['maxerr']<.03
            assert (a['ids'][:,0]==a['ids'][:,1]).all() and (a['ids'][:,0,0]==a['natural_ids'][:,0]).all()
            for k in [0,1]:
                info=a['head'+str(k)]
                assert np.allclose(info[:,:3].sum(1),1,atol=1e-5) and np.allclose(info[:,3],info[:,4],atol=.001,rtol=.001)
            y=a['option']*a['rms'][:,:,None];z=a['branchZ'][0][:,idx]
            assert np.allclose(a['direct'],D[options],atol=.00001)
            for j,n in enumerate(G8):
                assert abs(y[:,0]-y[:,arms.index('u'+str(n))]-z[:,j:j+1]*D[options,j]).max()<.001
            for aa,bb in [('clean','off'),('back','union')]:
                assert abs(y[:,arms.index(aa)]-y[:,arms.index(bb)]-z@D[options].T).max()<.001
            assert np.array_equal(a['ids'][:,:,0],np.array([x['topByArm']for x in allrows[row:row+size]]))
    for arm,tid in [('clean',3363),('off',3224),('back',3363),('u11873',3224)]:
        assert lookup(765,arm)['outputs'][0][0]==tid
    assert lookup(0,'clean','cross')['answer']=='city'
    for p in [R/'README.md',release/'README.md']:
        for z in re.findall(r'\]\(([^)]+)\)',p.read_text('utf8')):
            if not z.endswith('final.json'):assert (p.parent/z.split('#')[0]).is_file(),z
if __name__=='__main__':
    audit()
    if not 'verify'in sys.argv:
        assert not(R/'final.json').exists()
        rev=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        fs=sorted([*src.glob('p4770*.py'),*release.glob('*.*'),*(q for q in R.rglob('*')if q.is_file()and q.name!='final.json')])
        write(R/'final.json',dict(git=rev,tree='local P4770 scripts; existing changes preserved',seed=4770,center='skipped by request',time=time.strftime('%F %T'),run=read(release/'llama.json')['run'],entry='tests/gpt5/result/p4770/README.md',counts=dict(primary=3840,held=3200,postHoc=1024),retained={'main':'natural projected writes, branch z, causal scores and replay','cross':'exploratory single-label change, same frozen heads','registry':'native group sources, readout, cases and protocol'},bytes=sum(p.stat().st_size for p in fs),sha256={str(p.relative_to(ROOT)):sha(p)for p in fs}))
    m=read(R/'final.json')
    for k,h in m['sha256'].items():assert sha(ROOT/k)==h
    print('verified',len(m['sha256']),m['bytes'])
