from p4645_base import *
import re
def run():
    check_write(Y,1<<24)
    seal=read(Y/'seal.json')
    for path,h in seal.items():
        if 'model-'not in path:assert sha(ROOT/path)==h,path
    doc=read(Y/'panel.json');rr=doc['rows'];chunks=[];last='';summary={};panels=[]
    for tag in ['qwen','glm']:
        p=verified45(tag[0]+'map1');d=verified45(tag[0]+'drift1')
        for stage in [p,d]:
            plan=read(stage/'plan.json')
            assert plan['tag']==tag and plan['seal']==sha(Y/'seal.json') and plan['offline']
            for k,h in {**plan['code'],**plan['scripts']}.items():assert sha(Y.parent.parent/k)==h,k
            for k,h in plan['docs'].items():assert sha(Y/k)==h
            lines=(stage/'progress.log').read_text('utf8').splitlines()
            tm=[line[:19] for line in lines]
            assert 'complete' in lines[-1] and tm[0]>last
            last=tm[-1]
            dur=np.diff(np.array(tm,dtype='datetime64[s]')).astype(int);assert dur.max()<300
            chunks.append(dict(stage=stage.name,start=tm[0],end=tm[-1],maxGap=int(dur.max()),peakMiB=max(float(re.search('peak=([.0-9]+)',line)[1])for line in lines),sharedMiB=max(float(re.search('shared=([.0-9]+)',line)[1])for line in lines)))
        lock=read(p/'lock.json');opened=read(p/'opened.json')
        assert lock['time']<opened['time'] and sha(p/'lock.json')==opened['lock']
        for file,key in [('index.npz','index'),('predictions.npz','hash'),('fit.npy','fit')]:assert sha(p/file)==lock[key]
        z=np.load(p/'index.npz');te=z['test'];tr=z['train']
        assert set(te).isdisjoint(tr)and len(te)+len(tr)==len(z['pairs'])
        for fld in ['genus','family','id']:
            assert {rr[i][fld] for i in z['pairs'][te,0]}.isdisjoint(rr[i][fld]for i in z['pairs'][tr,0])
        ii,jj=z['pairs'][te].T;fam=np.array([rr[i]['family']for i in ii])
        assert all(not rr[i]['train'] for i in ii)
        assert len({tuple(sorted(x)) for x in z['pairs'][te]})==len(te)//2
        for i,j in z['pairs']:
            a,b=rr[i][tag],rr[j][tag]
            assert a['s']==b['s']and a['e']==b['e']
            for x,y in zip(a['ids'],b['ids']):
                assert x[:a['s']]==y[:a['s']]and x[a['e']:]==y[a['e']:]and x!=y
        raw=np.load(p/'test.npy').astype(float);pred=np.load(p/'predictions.npz')
        assert np.isfinite(raw).all() and all(np.isfinite(pred[k]).all()for k in pred.files)
        assert max(read(p/'checks.json')['errors'])<.002
        assert np.max(abs(raw[:,8]-raw[:,0]))<.002 and np.max(abs(raw[:,9]-raw[np.arange(len(raw))^1,0]))<.002
        donor=raw[np.arange(len(raw))^1,0]
        def energy(traces):
            x=(traces-donor)
            return ((x[:,:,None]-x[:,None,:])**2).mean((1,2))
        e=cluster(fam,energy(raw[:,0])).mean()
        rel=np.array([1-cluster(fam,energy(u)).mean()/e for u in raw.transpose(1,0,2)[:8]])
        record=read(Y/(tag+'.json'))
        assert np.allclose(rel,[x[0]for x in record['groups']['all']['gain']],atol=1e-9)
        flip=raw[:,0].argmax(1)!=raw[:,7].argmax(1)
        for key in pred:
            u=pred[key][te];w=u[:,0].argmax(1);final=(u[:,0]+u[:,7]).argmax(1)
            assert np.sum((w==raw[:,0].argmax(1))&flip&(final==raw[:,7].argmax(1)))==record['models'][key]['joint']
        tape=np.load(d/'effects.npz');m=tape['micro']
        assert np.max(abs(tape['slopes'][:,:,1]-tape['slopes'][:,:,0]-tape['parts'].sum((2,3))))<.002
        assert np.max(abs(m[...,0]-tape['parts'][...,4]))<.002
        assert np.max(abs(tape['values'][:,:2]-raw[tape['take']][:,[0,2]]))<.002
        assert (m[...,1]+1.e-14>=m[...,2]).all()
        metric=(1-m[:,:,:,2].sum(2)/m[:,:,:,1].sum(2))
        x=cluster(fam[tape['take']],metric).mean(0)
        assert np.allclose(x,read(Y/(tag+'_cancel.json'))['unit']['avg'])
        summary[tag]=dict(recovery=rel.tolist(),flips=int(flip.sum()),cancellation=x.tolist())
        panels.append((z['pairs'][te],np.load(Y/(tag+'_items.npz')),tape['take']))
    assert np.array_equal(panels[0][0],panels[1][0]) and np.array_equal(panels[0][2],panels[1][2])
    hit=panels[0][1]['ok'] & panels[1][1]['ok']
    df=~panels[0][1]['same']
    summary['common']=dict(knownDifferent=int(np.sum(hit&df)//2),knownSame=int(np.sum(hit&~df)//2))
    summary['runs']=chunks
    write(Y/'audit.json',summary);print(summary)
if __name__=='__main__':run()
