from p4632_base import *
def main():
    check_write(D,1<<30)
    for k in ['screen1','confirm1','jet1','tail1','function1']:
        path=done32(k)
        p=read(path/'plan.json')
        assert p['offline'] and p['seal']==sha(D/'seal.json')
        for file,h in p['scripts'].items():
            assert sha(D.parent.parent/file)==h,(k,file)
    for file,h in read(D/'seal.json').items():
        if 'model-'not in file:assert sha(ROOT/file)==h
    assert (D/'freeze.json').stat().st_mtime<(D/'confirm1/plan.json').stat().st_mtime
    data=read(D/'pool.json')
    passset=defaultdict(list)
    for stage in ['screen1','confirm1']:
        y=np.load(D/stage/'y.npy');j=0
        for i in read(D/stage/'idx.json'):
            a=data[i];sz=len(a['names'])
            for f in range(2):
                passset[i].append([int(y[j+r,ranges(a['k'])].argmax()) for r in range(sz)])
                j+=sz
        assert j==len(y)
    facts=read(D/'facts.json')
    for q in facts['facts']:
        u,v=q['ids']
        assert data[u]['genus']==data[v]['genus']==q['genus']
        assert int(data[u]['gold']==data[v]['gold'])==int(q['tag'][2])
        for i in [u,v]:
            assert len(passset[i])==4 and all(x==data[i]['gold']for row in passset[i]for x in row[:1+int(q['tag'][1])])
    summary=read(D/'summary.json')['dual']
    m=np.load(D/'jet1/moment.npy').astype(float)[-1,2,:66]
    gain=float(1-m[:,1].sum()/m[:,0].sum())
    assert np.isclose(summary['path'][-1][-1]['driftGain'][0],gain)
    # residual should be b + ||term||^2 + 2*<true-pred,term> in each leave-one-out.
    # Sum over terms yields (J-2)*b + 2*a - 2*<true,pred> + summed term norms.
    err=abs(m[:,9::3].sum(1)-4*m[:,1]-2*m[:,0]+2*m[:,8::3].sum(1)-m[:,7::3].sum(1))
    rel=float(err.sum()/m[:,0].sum())
    assert rel<.001
    y=np.load(D/'tail1/scores.npy').astype(float)
    z=y[2,:132,:11]-y[-1,:132,:11]
    z=z[::2]-z[1::2];rms=float(np.sqrt(z.var(1).mean()))
    assert np.isclose(rms,summary['tail']['noFeedback']['rms'][0])
    # Only physical object positions may be used at the hs14 boundary.
    pp=read(D/'jet1/pick.json')
    a=np.load(D/'jet1/states.npy',mmap_mode='r')
    worst=0
    for j,p in enumerate(pp):
        x=a[:,2*j:2*j+2,9:p['n']]
        assert np.isfinite(x).all()
        worst=max(worst,float(abs(x[0]-x[1]-x[2]+x[3]).max()))
    assert worst<.01
    rec=dict(when=time.strftime('%F %T'),gain=gain,feedback_rms=rms,energy_closure=rel,state_closure=worst,accepted_records=len(facts['facts']))
    write(D/'audit.json',rec);print(rec)
if __name__=='__main__':main()
