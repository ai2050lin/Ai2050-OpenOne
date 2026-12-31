"""Verify natural projections, controller, snapshots, and independent intervention reconstruction."""
from p4774_stats import *
def verify(stage):
    F=read(M/'lock.json');arms=F['arms'];j=arms.index
    root=R/stage;prefix='' if stage=='main'else 'select_'
    assert sha(M/'part0.npz')==F['source']
    for f,h in read(root/'done.json').items():assert sha(root/f)==h
    for seal in [R/'seal.json',R/(prefix+'seal.json')]:
        for f,h in read(seal).items():assert sha(ROOT/f)==h,f
    doc0=doc if stage=='main' else read(R/'select_input.json')
    ledger=[json.loads(line)for line in (R/(prefix+'case_results.jsonl')).read_text('utf8').splitlines()]
    assert len(ledger)==len(doc0['seq'])
    for i,r in enumerate(ledger):
        v=r['ids']
        assert v==doc0['seq'][i]
        assert sum(y!=w for y,w in zip(v,ledger[i^1]['ids']))==1
        if stage=='main':
            for b in [2,4]:assert sum(y!=w for y,w in zip(v,ledger[i^b]['ids']))==1
        else:assert sorted(v)==sorted(ledger[i//12*12+i%4]['ids'])
    check={};h0=[units.index(u) for u in anchor];ct=[units.index(u) for u in control]
    ranks=[]
    for path in sorted(root.glob('part*.npz')):
        b=int(path.stem[4:]);start=b if stage=='main'else b-256
        v=np.load(path);pr=v['proj'];rms=v['preRMS']
        assert v['err']<.001
        for l in range(14,32):
            p=v[f'p{l}']
            assert abs(p.sum((1,2))-pr[:,1+2*l]).max()<.001
            assert abs(v[f'mass{l}'].sum(2)-1).max()<.0001
            if b==0:
                i=np.r_[0:256:16,1:256:16];u=p[:,:,:,3].sum(2)/rms
                for h,mm in enumerate((u[i]-u[i+8]).mean(0)):
                    if (l,h)not in [(23,13),(23,25),(30,12),(30,18)]:ranks.append((float(mm),l,h))
        if not b:
            assert list(max(ranks)[1:])==F['head'][:2]
            continue
        assert not len(v['changed']) and v['maxerr']<.03
        assert np.array_equal(v['ids'][:,0],v['ids'][:,1])
        assert np.array_equal(v['ids'][:,:,0],[r['winners']for r in ledger[start:start+384]])
        assert np.array_equal(v['ids'][:,:,0]==tok[[words.index(r['answer'])for r in ledger[start:start+384]],None],[r['correct']for r in ledger[start:start+384]])
        y=v['option']*v['rms'][:,:,None];D=v['direct'];z=v['z'];u=v['up'];g=v['gate']
        assert abs(pr.sum(1)/rms-np.c_[g[0][:,h0],u[0][:,h0]]).max()<.001
        assert abs(g/(1+np.exp(-g))*u-z).max()<.001
        for h,stem in [(h0,'off'),(ct,'ctl')]:
            for mask in range(1,8):
                ids=[v0 for n,v0 in enumerate(h) if mask&(1<<n)]
                assert abs(y[:,0]-y[:,j(stem+str(mask))]-z[0][:,ids]@D[:,ids].T).max()<.001
        cfg=read(old73/'main/lock.json')['fit']
        for key in ['cut','old','all']:
            k=j(key);pred=(z[k]-cfg['mu'])/cfg['scale']@np.asarray(cfg['beta'])[:,0]+cfg['average'][0]
            assert abs(pred-v['pred'+key]).max()<.00001
            for h,ids in [('one',h0[:1]),('two',h0[1:]),('three',h0),('control',ct[:1])]:
                assert abs(y[:,j(key+'_'+h)]-y[:,k]-(z[0]-z[k])[:,ids]@D[:,ids].T).max()<.001
            h=h0[0];silu=lambda t:t/(1+np.exp(-t))
            for suffix,amplitude in [('pred',pred),('gate',silu(g[0,:,h])*u[k,:,h]-z[k,:,h]),('up',silu(g[k,:,h])*u[0,:,h]-z[k,:,h])]:
                assert abs(y[:,j(key+'_'+suffix)]-y[:,k]-amplitude[:,None]*D[:,h]).max()<.001
        check[path.name]=float(v['maxerr'])
    print(stage,'verified',len(ledger),max(check.values()))
if __name__=='__main__':
    for tag in sys.argv[1:] or ['main','select']:verify(tag)
