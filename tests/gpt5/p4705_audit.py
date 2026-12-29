"""Read-only recomputation via 55 two-colour margins, separate regression and count checks."""
from p4705_panel import *
import json
def verify(tg):
    f=R/tg[0]
    for k,v in read(f/'done.json').items():assert sha(f/k)==v
    for k,v in read(f/'forecast.json').items():assert sha(f/k)==v
    assert read(f/'plan.json')['seal']==sha(R/'seal.json')
    log=(f/'progress.log').read_text('utf8')
    assert log.index('forecast_locked')<log.index(' test ')<log.index(' three ')
    paths=[R/'seal.json',f/'plan.json',f/'train.npz',f/'pred.npz',f/'forecast.json',f/'test.npz',f/'three.npz']
    times=[x.stat().st_mtime_ns for x in paths];assert times==sorted(times)
    data=read(R/f'{tg}.json')
    assert data==build(tg)
    tok=Tokenizer.from_file(str(MODELS[tg]/'tokenizer.json'))
    assert all(tok.encode(r['text']).ids==r['ids']for r in data['rows']+data['three'])
    pre=np.load(prev04/tg[0]/'arms.npz')
    scores=read(R/f'{tg}_stats.json')
    tr=np.load(f/'train.npz')
    te=np.load(f/'test.npz')
    tri=np.load(f/'three.npz')
    ids=np.array([r['index']for r in data['rows']])
    errors=[]
    def check(x,y):errors.append(float(abs(np.asarray(x)-np.asarray(y)).max()))
    assert max(read(f/'audit.json').values())<.005
    for i,z in enumerate([tr,te,tri]):
        assert all(np.isfinite(v).all() for v in z.values())
        assert abs(z['base']-z['natural']).max()<.005
        if i<2:
            x=z['trace'];assert x.shape==(describe(tg)['blocks']-14,512,7)
            assert (x[:,:,2]>0).all()
            assert abs(z['base']-pre['natural'][ids[512*i:512*(i+1)]]).max()<.005
            check(x[:,:,2],np.minimum(x[:,:,0],x[:,:,1]))
            for k in [5,6]:check(x[:,:,k]/x[:,:,2],1.)
    assert abs(te['goal']-pre['target'][ids[512:]-1024]).max()<.005
    assert abs(tri['postK']-tri['inv']).max()<.005 and abs(tri['postPair']-tri['base']).max()<.005
    a,b=np.triu_indices(11,1)
    def margins(x):return x[:,a].astype(float)-x[:,b]
    def center55(y):
        out=np.zeros((512,11))
        for k,(i,j)in enumerate(zip(a,b)):
            out[:,i]+=y[:,k]
            out[:,j]-=y[:,k]
        return out/11
    D=margins(te['goal'])-margins(te['base'])
    e=(D*D).sum()
    q=scores['binary'];check(q['den'],e/11)
    for key in 'SUWRT':
        delta=(margins(te[key+'p1'])-margins(te[key+'m1']))/.2
        check(q['parts'][key]['projection'][0],(delta*D).sum()/e)
        check(q['parts'][key]['rms'][0],np.sqrt((delta**2).sum()/e))
    def label_set(z):
        t=margins(z['goal'])-margins(z['base'])
        slopes=[(margins(z[u+'p1'])-margins(z[u+'m1']))*5 for u in 'SU']
        return np.column_stack([center55(v) for v in slopes]+[(t*v).sum(1)/(11+(t*t).sum(1)) for v in slopes]+[center55(t)])
    train=label_set(tr)
    test=label_set(te)
    P0=np.load(f/'pred.npz')
    m=train.reshape(32,16,-1).mean(0)
    F=np.tile(m,(32,1))
    check(F,P0['frame'])
    for k in [0,8,14]:
        gram=np.load(prev04/tg[0]/f'gram{k}.npy',mmap_mode='r')
        parts=[a0[np.ix_(ids,ids[:512])].astype(float)for a0 in gram]
        six=np.mean(parts[5:],0)
        g=(sum(parts[:4])/4+parts[4]+six)/3
        h=six-six[np.arange(1024)^1]
        h=h-h[:,np.arange(512)^1]
        g+=g*g+h/max(.00001,np.trace(h[:512])/512)
        g-=g[:512].mean(0)
        g-=g.mean(1,keepdims=True)
        M=np.linalg.solve(g[:512]+np.eye(512)*.05,g[512:].T).T
        check(P0['h'+str(k)],F+M@(train-F))
        check(P0['raw'+str(k)],train.mean(0)+M@(train-train.mean(0)))
    for label,l,h in [('S',0,11),('U',11,22),('gS',22,23),('gU',23,24),('d',24,35)]:
        z=test[:,l:h]
        den=((z-train[:,l:h].mean(0))**2).sum()
        for name,pred in P0.items():
            check(1-((z-pred[:,l:h])**2).sum()/den,scores['pred'][label]['scores'][name][0])

    cal=np.load(prev02/tg[0]/'arms.npz')['cal'][96:].reshape(32,3,11).argmax(2)
    for j,key in enumerate(['literal','meaning','letter','null']):
        ids=[i for i,row in enumerate(data['three']) if row['mode']==j]
        def gap(n):return margins(tri[n][ids])
        u=gap('V')-gap('inv');v=gap('goal')-gap('back')
        stat=scores['cycle'][key]
        check((u*v).sum()/11/len(u),stat['C'][0])
        check((u*v).sum()/np.linalg.norm(u)/np.linalg.norm(v),stat['cosine'][0])
        values=[]
        for i in ids:
            r=data['three'][i]
            x=cal[r['group']]
            if len(set(x))==1:continue
            hits=x==tri['natural'][i].argmax()
            values.append(1.5*float(hits[r['slot']])-.5*hits.sum())
        check(np.mean(values),stat['behavior'][0])
        check(len(values),stat['n'])
    cases=[json.loads(line) for line in (R/f'{tg}_cases.jsonl').read_text('utf8').splitlines()]
    assert len(cases)==1664
    for j,r in enumerate(cases):
        if j<512:
            assert r['prompt']==data['rows'][512+j]['text']
            assert r['winner']==colors[te['base'][j].argmax()]
        else:
            assert r['prompt']==data['three'][j-512]['text']
            for k,v in r['winner'].items():assert v==colors[tri[k][j-512].argmax()]
    assert max(errors)<1e-4,max(errors)
    print(tg,'verified',len(errors),'max diff',max(errors),read(f/'audit.json'))
    return dict(count=len(errors),max_error=max(errors),cases=len(cases),max_replay=max(read(f/'audit.json').values()))
if __name__=='__main__':
    old.verify(R/'seal.json');old.verify(R/'extra_lock.json')
    out={k:verify(k)for k in sys.argv[1:]or MODELS}
    if len(out)==3 and not (R/'audit.json').exists():write(R/'audit.json',out)
    if (R/'final.json').exists():old.verify(R/'final.json')
