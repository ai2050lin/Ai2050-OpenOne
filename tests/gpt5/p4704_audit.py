"""Verify technical identity and recompute scores with a different basis and a primal solve order."""
from p4704_panel import *
import json, itertools
def verify(tag):
    root=R/tag[0]
    assert read(root/'plan.json')['seal']==sha(R/'seal.json')
    for f,h in read(root/'done.json').items():assert sha(root/f)==h
    assert (R/'seal.json').stat().st_mtime_ns<(root/'plan.json').stat().st_mtime_ns
    assert (R/'diag_lock.json').stat().st_mtime_ns<(root/'arms.npz').stat().st_mtime_ns
    doc=read(R/(tag+'.json'))
    assert doc==prepare(tag)
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    assert all(tok.encode(r['text']).ids==r['ids']for r in doc['cal']+doc['rows'])
    technical=read(root/'audit.json')
    assert max(technical['errors'].values())<.005
    aa=dict(np.load(root/'arms.npz'))
    assert len(aa)==19 and all(np.isfinite(v).all()for v in aa.values())
    assert np.max(abs(aa['F000']-aa['natural'][1024:]))<.005
    assert np.max(abs(aa['F111']-aa['target']))<.005
    assert np.max(abs(aa['natural'][:1024]-np.load(prev02/tag[0]/'arms.npz')['base'][:2048:2]))<.005
    a,b=np.triu_indices(11,1)
    def gap(v):return v[:,a].astype(float)-v[:,b]
    x=gap(aa['F000']);y=gap(aa['target']);d=y-x
    aa['opp']=aa['natural'][1024:][np.arange(1024)^1]
    ss=read(R/(tag+'_stats.json'))['all']
    diffs=[]
    def check(u,v):diffs.append(float(np.max(abs(np.array(u)-np.array(v)))))
    e=(d*d).sum()
    check(e/11,ss['den'])
    rv={}
    for key,s0 in ss['effect'].items():
        z=gap(aa[key])
        rv[key]=1-((z-y)**2).sum()/e
        check(rv[key],s0['R'][0])
        check(((z-x)*d).sum()/e,s0['p'][0])
    for j,name in enumerate(['S','L','U']):
        vals=[]
        for order in itertools.permutations(range(3)):
            w=list('000')
            for k in order:
                r=rv['F'+''.join(w)];w[k]='1'
                if k==j:vals.append(rv['F'+''.join(w)]-r)
        check(np.mean(vals),ss['parts'][name]['marginal'][0])
    for i,key in enumerate(['V','K','KV'],1):
        delta=gap(aa[f'X{i+4:03b}'])-gap(aa[f'X{i:03b}'])
        check((delta*d).sum()/e,ss['projections'][key][0])
    count=0
    for line in (R/f'{tag}_cases.jsonl').read_text('utf8').splitlines():
        record=json.loads(line)
        assert record['prompt']==doc['rows'][count+1024]['text']
        for code,val in record['winners'].items():assert val==colors[aa[code][count].argmax()]
        count+=1
    assert count==1024
    tr=dict(np.load(root/'trace.npz'))
    assert all(np.isfinite(v).all()for v in tr.values())
    assert tr['obs'].shape==(describe(tag)['blocks'],2048,6,9)
    assert np.allclose(tr['obs'][:,::2,:,8],tr['obs'][:,1::2,:,8])
    for i,key in enumerate(technical['arms']):
        se=tr['energy'][:, :,i].astype(float).sum((0,1))
        check(1-se[1]/se[2],read(R/f'{tag}_layers.json')['V'][key]['R'][0])
    # Refit with train-train and test-train only. Solve against cross-kernel instead of targets.
    n=1024
    labels=['A','dA','dV','ref','dRef','dO']
    t=np.stack([np.sqrt((tr['obs'][15:,:,:,idx].astype(float)**2).sum(2)).T for idx in [0,3,8,1,4,5]],1)
    train=t[:n].reshape(n,-1);actual=t[n:]
    pred=dict(np.load(R/f'{tag}_pred.npz'))
    check(train.mean(0),pred['mean'][0])
    check(train.reshape(32,32,-1).mean(0),pred['frame'][:32])
    for h in [0,8,14]:
        gram=np.load(root/f'gram{h}.npy',mmap_mode='r')
        G=np.zeros((n*2,n))
        for i,u in enumerate(gram):
            assert np.abs(u.diagonal()-1).max()<.0001
            G+=u[:,:n].astype(float)/(12 if i<4 else 3 if i==4 else 18)
        G*=1+G
        G-=G[:n].mean(0)
        G-=G.mean(1,keepdims=True)
        matrix=np.linalg.solve((G[:n]+np.eye(n)*.05).T,G[n:].T).T
        check(pred[f'h{h}'],train.mean(0)+matrix@(train-train.mean(0)))
    info=read(R/f'{tag}_pred.json')
    var=np.mean(t[:n]**2,0)
    for j,key in enumerate(labels):
        def loss(k):return (((pred[k].reshape(actual.shape)[:,j]-actual[:,j])**2)/var[j]).sum()
        for mode in pred:check(1-loss(mode)/loss('mean'),info[key]['point'][mode][0])
    assert max(diffs)<.0001,max(diffs)
    print(tag,'verified',len(diffs),max(diffs),'replay',max(technical['errors'].values()))
    return dict(records=count,checks=len(diffs),max_abs=max(diffs),technical=technical['errors'])
if __name__=='__main__':
    old.verify(R/'seal.json');old.verify(R/'diag_lock.json')
    checks={tag:verify(tag)for tag in sys.argv[1:]or MODELS}
    if len(checks)==3:
        if (R/'audit.json').exists():
            data=read(R/'audit.json')
            for tag,c in checks.items():
                assert c['checks']==data[tag]['checks'] and c['technical']==data[tag]['technical']
        else:write(R/'audit.json',checks)
        if (R/'final.json').exists():old.verify(R/'final.json')
