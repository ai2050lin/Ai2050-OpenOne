"""Same-machine arithmetic verification. No GPU or refit."""
from p4583_eval import *
def audit():
    check(R82/'final.json',PRE82)
    for root in [CA,TR,EV]:
        z=jsonread(root/'index.json');check(root.parent/'offline_plan.json',z['plan'])
        doc=jsonread(root.parent/'offline_plan.json')
        need(z['state']=='completed'and doc['phase']==4583,'run')
        check(R83/'protocol.md',doc['design']['protocol'])
        for f,h in z['files'].items():check(root/f,h)
        for f,h in doc['code'].items():
            file=Path(__file__).with_name(f)
            if f=='p4583_eval.py' and root==TR:file=R83/'eval1-source.txt'
            if f=='p4583_audit.py':file=R83/'audit-initial.txt'
            check(file,h)
    pp=jsonread(PA);n=len(pp['plants'])
    tok=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    check(b.MODEL/'tokenizer.json',pp['tokenizer'])
    check(P/'p4534/pairs/local/panel.npz',pp['panel'])
    check(P/'p4531/material/local/questions.json',pp['questions'])
    for i,r in enumerate(pp['rows']):
        u=i//2%2;f=i%2
        need([i//4,u,f]==[r[k]for k in ['plant','form','frame']],'ordering')
        need(tok.decode(r['ids'])==pp['prefix'][f]+pp['plants'][i//4]['names'][u]+pp['suffix'],'input')
    z=np.load(CA/'score.npy').astype(float)
    need(np.array_equal(z[:,0],z[:,-1]),'replay')
    err=np.var(z-z[:,9:10],axis=-1).reshape(n,2,2,11)
    ca=jsonread(R83/'causal.json')
    L=valid(pp['rows']).sum(1).reshape(n,2,2)
    for u in range(2):
        for f in range(2):
            good=L[:,1-u,f]==L[np.arange(n)^1,1-u,f]
            val=err[good,u,f].sum(0)
            stats=ca['results'][str(u)+str(f)]
            need(np.allclose(1-val[:9]/val[0],[stats[key]['value'] for key in ARMS82]),'cause')
    m=jsonread(R83/'summary.json')
    v=un(np.load(TEST/'v.npy')).astype(float)
    truth=np.concatenate([v[:,0],v[:,0]-v[:,1]],1)
    def sse(y):return ((truth-y)[keep[id0]].reshape(-1,2,1024)**2).sum((0,2))
    for k,f in [('direct',PRED/'read0.npy'),('old',PRED/'roll_conditional.npy'),('cross_joint',EV/'prediction.npy')]:
        score=1-sse(np.load(f))/sse(np.load(PRED/'position.npy'))
        need(np.allclose(score,[m['metrics']['primary'][a][k]['value']for a in 'VD'],atol=2e-6),k)
    for k,file,part in [('primary',EV/'metric.npz',keep[id0]),('transfer',EV/'transfermetric.npz',slice(None))]:
        a=np.load(file)
        values=a['v'][part].sum(0);hh=a['h'][part].sum(0)
        for ii,lab in enumerate(labels):
            need(np.allclose([1-hh[ii]/hh[0],*(1-values[:,ii]/values[:,0])],[m['metrics'][k][x][lab]['value']for x in 'HVD']),'metrics')
    print('Verified identities, tokenization, run hashes, E replay, 36 arm effects, all metrics and 3 full forecasts.')
def finish():
    dest=R83/'final.json'
    paths=[v for v in R83.rglob('*')if v.is_file() and v!=dest]+list(Path(__file__).parent.glob('p4583*.*'))
    docs={x.relative_to(ROOT).as_posix():sha(x)for x in sorted(paths)}
    meta=dict(phase=4583,files=docs,parent=PRE82,scope='offline development/transfer. Same host. No independent certification.')
    if not dest.exists():save(dest,meta)
    else:need(meta==jsonread(dest),'hash')
    print(len(paths),sum(x.stat().st_size for x in paths),sha(dest))
if __name__=='__main__':
    audit()
    if sys.argv[-1]=='finish':finish()
