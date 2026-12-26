"""Independent numerical checks and cross-model intersection, no new GPU calls."""
from p4643_base import *
import re
def run():
    check_write(W,1<<23)
    out={};joined=[];runs=[];previous=''
    panel=read(A/'panel.json')
    for k,h in read(W/'seal.json').items():
        if 'model-' not in k:assert sha(ROOT/k)==h,k
    for tag in ['qwen','glm']:
        p=verified(tag[0]+'map1');d=verified(tag[0]+'drift1')
        for stage in [p,d]:
            plan=read(stage/'plan.json')
            for k,h in {**plan['code'],**plan['scripts']}.items():assert sha(W.parent.parent/k)==h,k
            for k,h in plan['docs'].items():assert sha(W/k)==h
            assert plan['tag']==tag and plan['seal']==sha(W/'seal.json') and plan['offline']
            lines=(stage/'progress.log').read_text('utf8').splitlines()
            tm=[line[:19] for line in lines]
            assert 'complete' in lines[-1] and tm[0]>previous
            previous=tm[-1]
            dur=np.diff(np.array(tm,dtype='datetime64[s]')).astype(int)
            assert dur.max()<300
            runs.append(dict(stage=stage.name,start=tm[0],end=tm[-1],maxGap=int(dur.max()),peakMiB=max(float(re.search('peak=([.0-9]+)',line)[1])for line in lines),sharedMiB=max(float(re.search('shared=([.0-9]+)',line)[1])for line in lines)))
        pred=np.load(p/'forecast.npz');b0=np.load(p/'test.npy').astype(float)
        z=np.load(p/'design.npz');ix=z['test'];n=len(ix);r=[panel[i] for i in ix]
        assert all(not u['train'] for u in r) and all(panel[i]['train']for i in z['train'])
        assert len(ix)==1348 and len(z['train'])==714 and max(read(p/'checks.json'))<.002
        assert all(j<k for j,k in zip(ix,ix[1:]))
        lock=read(p/'lock.json');assert lock['time']<read(p/'open.json')['time']
        assert lock['hash']==sha(p/'forecast.npz')
        ii=np.repeat(np.arange(n),[u[tag]['end']-u[tag]['start'] for u in r])
        y=b0[:n];ref=b0[n:];u=y[ii]-ref
        keep=np.isin(z['ii'],ix)
        h=pred['h14_d'][keep];joint=pred['joint_d'][keep]
        def strongest(z):
            power=(z[:,:,None]-z[:,None,:])**2
            return np.array([power[ii==k].sum((1,2)).argmax()for k in range(n)])
        real=strongest(u);guess=strongest(h);sel=strongest(joint)
        assert np.all(sel+[o[tag]['start']for o in r]==z['sel'][ix])
        y0=pred['h14_b'][ix][ii];flip=y[ii].argmax(1)!=ref.argmax(1)
        ht=(y0.argmax(1)==y[ii].argmax(1))&((y0-h).argmax(1)==ref.argmax(1))&flip
        summary=read(W/(tag+'.json'));rec=summary['models']['h14']
        assert sum(real==guess)==rec['peak']and sum(ht)==rec['all']['correct']and sum(flip)==rec['all']['flip']
        ok=y.argmax(1)==[v['gold']for v in r]
        assert all(r[j]['id']==r[j^1]['id']for j in range(n))
        a=z['donors']
        for i,j,same in a:
            assert i%2!=j%2 and panel[i]['id']!=panel[j]['id'] and panel[i]['genus']==panel[j]['genus']
            assert same==(panel[i]['gold']==panel[j]['gold'])
        j,k=np.searchsorted(ix,a[:,:2]).T;qualified=ok&ok[np.arange(n)^1]
        test=qualified[j]&qualified[k]&a[:,2].astype(bool)
        assert sum(test)==summary['rescue']['eligible']['n']
        ab_ix=np.r_[0,np.cumsum(np.bincount(ii))[:-1]]+sel
        rescue=np.load(p/'rescue.npy').astype(float)
        def power(v):
            return ((v[...,None,:]-v[...,None])**2).sum((-1,-2))
        er=power(rescue-y[j,None]);delta=er[:,2]-er[:,1];hole=power(u[ab_ix[j]])
        fam=np.array([r[i]['group'] for i in j])
        gain=cluster(fam[test],delta[test]).mean()/cluster(fam[test],hole[test]).mean()
        assert abs(gain-summary['rescue']['eligible']['gain'][0])<1e-6
        assert np.isfinite(pred['joint_d']).all()
        for k in ['dynamic']+(['orange']if tag=='qwen' else []):
            t0=np.load(d/(k+'.npz'));q=t0['parts'];sl=t0['slopes']
            assert abs(sl[:,2]-sl[:,0]-q.sum((1,2,3))).max()<.002
            assert abs(t0['micro'][...,0]-q[...,4]).max()<.002
        joined.append((ix,qualified,real==guess))
        out[tag]=dict(n=n,hit=int(sum(ht)),peak=int(sum(real==guess)),eligibleGain=gain)
    assert np.array_equal(joined[0][0],joined[1][0])
    mask=joined[0][1]&joined[1][1]
    out.update(common=dict(rows=int(mask.sum()),peak=[int(np.sum(mask&v[2]))for v in joined]),runs=runs)
    write(W/'audit.json',out);print(out)
if __name__=='__main__':run()
