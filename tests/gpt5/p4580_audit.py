"""Local re-aggregation from native arrays. No network, no extra GPU pass."""
from p4580_trace import *
def audit(f):
    s=take('score',f).astype(float)
    stat=jsonread(B/f'stats{f}.json')
    need(s.shape==(2320,2,36,11) and np.isfinite(s).all(),'scores')
    need(np.array_equal(s[:,:,0],scores79(f)[:,[0,2],0]),'baseline')
    h=take('heads',f)
    need(np.array_equal(assignment(),h[:,0,:3]) and np.all(h[:,0,:3]==h[:,1,:3]),'assignment')
    for sel,ids in splits.items():
        rows=(4*ids[:,None]+np.arange(4)).ravel()
        for j in (0,1):
            y=s[rows,j]
            z=s[rows,1-j,0]
            gap=np.var(y-z[:,None],axis=-1)
            data=stat['panels'][sel]
            def checkgain(k,idx,vals):
                r=np.array([data[k][n][j][0]for n in names[1:]])
                need(np.allclose(r,1-vals[idx].sum(0)/gap[idx,0].sum()),k)
            checkgain('all',slice(None),gap[:,1:8])
            checkgain('balanced',slice(None),gap[:,8:29].reshape(-1,3,7).mean(1))
            checkgain('max',slice(None),gap[:,29:])
            y0=h[rows,j,:3]==stat['chosen']
            checkgain('ranked',y0.any(-1),(gap[:,8:29].reshape(-1,3,7)*y0[:,:,None]).sum(1))
            need(np.array_equal((y.argmax(-1)!=y[:,:1].argmax(-1)).sum(0),data['changes'][j]),'top')
    raw=take('V',f).astype(float).reshape(len(rid),2,-1)
    x=take('x52',f).astype(float)
    err=pair(raw)-pair(x[:,:,:-1]/x[:,:,-1:])
    r=jsonread(B/f'trace{f}.json')
    need(np.allclose((err**2).sum()/(pair(raw)**2).sum(),r['relativeError'][-1][0]),'trace')
    need(not pair(raw)[first].any(),'invariant')
    for fi in ['K','V','Q','mag','alpha']:
        need(np.isfinite(take(fi,f)).all(),fi)
    vals=np.load(B/f'piece{f}.npy').sum(0)
    need(np.allclose(1-vals/vals[:1],np.array(jsonread(B/f'piece{f}.json')['results']['all']['R'])[:,:,0]),'forecast')
    s1=s[568:]
    v=s1[:,0,4]-s1[:,0,0]
    table=jsonread(B/'predict.json')
    for src in (0,1):
        p=np.load(B/f'pred{src}.npy')[f,:,:,2]
        val=1-(p-center11(v)[:,None]).var(-1).sum(0)/v.var(-1).sum()
        obj=table[f'{src}{f}']['total']
        need(np.allclose(val,[obj[n][2][0] for n in ['name8','terminal','whole','weighted','paired','query','interaction','embedding','lengthForm','mean']],atol=2.e-6),'effect')
    print(f,'verified endpoints, hits, 168 effects, projections, predictions')
def finish():
    idx=jsonread(U/'index.json')
    need(idx['state']=='completed','stage')
    for n,h in plan['code'].items():check(Path(__file__).with_name(n),h)
    for n,h in idx['files'].items():check(U/n,h)
    for f in (0,1):audit(f)
    files=[p for p in ROOT80.rglob('*')if p.is_file()and p!=ROOT80/'final.json']+list(Path(__file__).parent.glob('p4580*.*'))
    m=dict(phase=4580,parent=PR79,scope='Local offline only. Prior panel, same machine. No client or weight changes.',files={f.relative_to(ROOT).as_posix():sha(f)for f in sorted(files)})
    dst=ROOT80/'final.json'
    if dst.exists():need(jsonread(dst)==m,'final')
    else:save(dst,m)
    print(len(files),sum(f.stat().st_size for f in files),sha(dst))
if __name__=='__main__':
    if sys.argv[-1]=='finish':finish()
    else:
        for f in (0,1):audit(f)
