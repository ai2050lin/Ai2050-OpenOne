"""Read-only arithmetic checks before local delivery, independent of training and score routines."""
from p4642_base import *
def audit():
    check_write(A,1<<24)
    report={};rows=read(A/'panel.json')
    for p in [M,Z]:
        for k,h in read(p/'final.json')['files'].items():assert sha(ROOT/k)==h,k
    for k,h in read(A/'seal.json').items():
        if 'model-' not in k:assert sha(ROOT/k)==h,k
    for tag in ['qwen','glm']:
        u=valid42(tag[0]+'map1');v=valid42(tag[0]+'drift1')
        for path in (u,v):
            plan=read(path/'plan.json');assert plan['seal']==sha(A/'seal.json')and plan['tag']==tag
            for k,h in plan['scripts'].items():assert sha(A.parent.parent/k)==h,k
        lock=read(u/'lock.json');reveal=read(u/'opened.json')
        assert sha(u/'lock.json')==reveal['lock'] and lock['time']<reveal['time'] and lock['hash']==sha(u/'forecast.npz') and lock['train']==sha(u/'fit.npy')
        if tag=='glm':
            assert all(read(A/k)['time']<reveal['time']for k in ['anchor_lock.json','c_lock.json','calibration.json'])
            assert read(A/'qdrift1/plan.json')['start']<read(u/'plan.json')['start']
        ix=read(u/'index.json');sel=ix['test'];tr=ix['train']
        assert tr==lock['tr']and sorted(sel+tr)==list(range(len(rows)))and all(rows[i]['q']==1 for i in sel)
        assert all(not {rows[i][k]for i in sel}&{rows[i][k]for i in tr}for k in ('name','id','group'))
        y=np.load(u/'y.npy').astype(float);d=read(A/(tag+'.json'));p=np.load(u/'forecast.npz')
        a,b=np.triu_indices(11,1);f=np.array([rows[i]['group']for i in sel])
        for name,info in d['models'].items():
            if name not in p:continue
            q=p[name][sel];pred=q.copy();pred[:,1:]+=pred[:,:1];z=pred.argmax(2);w=y.argmax(2)
            assert ((w[:,1:]!=w[:,:1])&(z[:,:1]==w[:,:1])&(z[:,1:]==w[:,1:])).sum(0).tolist()==info['both']
            er=pred-y;er[:,1:]-=er[:,:1]
            e=((er[:,:,a]-er[:,:,b])**2).mean(-1)
            assert np.allclose(np.sqrt(np.mean([e[f==g].mean(0)for g in sorted(set(f))],0)),info['rms'])
        delta=y[:,1:]-y[:,:1];q=delta[:,:,a]-delta[:,:,b]
        assert ((q[::2]*q[1::2]).sum(-1)<0).sum(0).tolist()==d['groups']['all']['negative'][1:]
        act=(q[:,0]*q[:,3]).sum(1)>=0;clean=[];got=[]
        for j,i in enumerate(sel):
            h=rows[i][tag];n=h['end']-h['start'];k=h['k'];rand=set(h['random'])
            assert len(rand)==k and n>k>=1
            if not rows[i]['two'] or rand in [set(range(n-k,n)),set(range(n-k)),{n-1},set(range(n-1))]:continue
            clean.append(j)
            chosen=(n-1 if rows[i]['form']else n-k-1)
            got.append(act[j]==((chosen in rand)==bool(rows[i]['form'])))
        nd=read(A/(tag+'_anchor.json'))['end']['clean']
        assert len(got)==nd['n'] and sum(got)==nd['correct']['role']
        h=np.load(v/'drift.npz');idx=read(v/'index.json')
        assert max(idx['checks'].values())<.002 and abs(h['parts'].sum((1,2))-np.diff(h['slopes'],axis=1).ravel()).max()<.002
        assert (h['ref'][:len(idx['idx'])]==y[[sel.index(i) for i in idx['idx']],:2]).all()
        ex=d['example'];assert np.allclose(ex['gap'],(y[:,:,10]-y[:,:,9])[ex['idx']:ex['idx']+2])
        report[tag]=dict(n=len(sel),clean=len(got),hit=int(sum(got)),checks=idx['checks'],map=ix['check'])
    logs=[s for p in A.glob('*/progress.log')for s in p.read_text().splitlines()]
    report['gpuMiB']=max(int(q.split('peak=')[1].split()[0])for q in logs)
    report['sharedMiB']=max(float(q.split('shared=')[1].split()[0])for q in logs)
    write(A/'audit.json',report);print(report)
if __name__=='__main__':audit()
