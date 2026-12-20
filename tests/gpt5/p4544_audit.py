"""Machine-local independent recalculation of primary path effects and losses, receipts and provenance."""
from p4544_base import *
import re
TAGS='reuse routes scores prior learn fit predict accuracy guard length rebuild regen'.split()
def rows(tag,k):
    with (D/tag/'local'/(k+'.csv')).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def run():
    print(now(),'parent',flush=True)
    check_write(D,64*2**20);prev()
    code={n.name:sha(n)for n in sorted(HERE.glob('p4544_*.py'))}
    success={};gpu_log={};reports={};harm=0;total=0
    for tag in TAGS:
        plan=read(D/tag/'offline_plan.json');success[tag]=verify(tag)
        require(all(success[k]==h for k,h in plan['dependencies'].items()),'dependency '+tag)
        require(plan['snapshot']==read(SRC43/'frame/offline_plan.json')['snapshot'] and plan['receipt']is None,'snapshot')
        if plan['design'].get('cuda'):
            root=D/tag/'local';rt=read(root/'runtime.json')
            require(rt['offline']and rt['receipt']is None and rt['plan']==sha(root.parent/'offline_plan.json'),tag)
            logs=(root/'output.log').read_text(encoding='utf8').splitlines()
            require(' done 'in logs[-1]and ' start 'in logs[0],'log')
            def series(k):return [float(re.search(' '+k+'=([0-9.]+)',s)[1])for s in logs]
            gpu_log[tag]=dict(seconds=series('elapsed_s')[-1],peak=max(series('peak_MiB')),shared=max(series('shared_MiB')),start=logs[0].split()[0],end=logs[-1].split()[0])
    X,raw,ix,u,j,ids,end,diff,same,tok=layout42();m=X['meta']
    require(len(set(raw[:2996]))==2996 and len(set(m['subject'][ix]))==426 and not set(split()[1])&set(m['family'][ix]),'unique')
    c=(same&(np.cumsum(diff,1)>0)).any(1)
    require(c[:2996].sum()>0,'eligible')
    baseline=np.load(SRC/'chain/local/chain.npz')
    for tag,score in [('routes','scores'),('predict','accuracy'),('rebuild','regen')]:
        print(now(),tag,flush=True)
        keys=read(D/tag/'offline_plan.json')['design']['arms']
        root=D/tag/'local';z=np.load(root/'intervene.npz')
        require(np.array_equal(z['ix'],ix)and np.array_equal(z['raw'],raw),'identity')
        for k in ['native','V28','V30']:require(np.array_equal(z[k][:,:4],baseline[k][:,[0,1,4,5]]),'baseline')
        for k in ['hs12','h40']:require(np.load(root/(k+'.npy'),mmap_mode='r').shape==(3000,len(keys)-4,5120),'saves')
        def collect(f):
            return {(r['order'],r['pool'],r['where'],r['mode'],r['arm']):r for r in rows(score,f) if r['reg']=='1'}
        effects,answers=collect('effects'),collect('answers')
        for pool in ['primary','same']:
            for o in [0,1]:
                for sub in ['all','C']:
                    r=np.flatnonzero(((raw//8<413)==(pool=='primary')) & ((raw%8)//4==1) & ((raw%4)//2==o) & (np.arange(len(raw))<2996) & (c|(sub=='all')))
                    if pool=='primary':require(len(r)==(764 if sub=='all' else 708),'n')
                    _,idx,count=np.unique(m['genus'][ix[r]],return_inverse=True,return_counts=True)
                    for mode in ['native','read']:
                        W=z[mode][r,:,:11].astype(float)
                        norm=lambda y:(np.var(y,axis=-1)/count[idx]).sum()
                        choice=W.argmax(-1);choice[(W==W.max(-1,keepdims=True)).sum(-1)>1]=-1
                        valid=(choice[:,0]==m['gold'][ix[r]])
                        for i,k in enumerate(keys):
                            wanted=1-norm(W[:,i]-W[:,1])/norm(W[:,0]-W[:,1])
                            lost=np.sum(valid&(choice[:,i]!=choice[:,0]))
                            a=(str(o),pool,sub,mode,k)
                            require(abs(float(effects[a]['R'])-wanted)<1e-10 and lost==int(answers[a]['lost']),'score '+str(a))
                            harm+=1
                            if tag=='rebuild' and sub=='C' and i>=4:
                                rr=1-norm(W[:,i]-W[:,4])/norm(W[:,4]-W[:,6])
                                if 'conditional' not in reports:reports['conditional']=collect('conditional')
                                require(abs(float(reports['conditional'][a]['R'])-rr)<1e-10,'regeneration')
                                total+=1
    scores=rows('guard','risk')
    for r in scores:
        if r['model']!='base':continue
        require(int(r['alert'])==0 and int(r['damage'])==int(answers[r['order'],'same','all',r['mode'],'W']['lost']),'risk')
    for i,j in zip(list(gpu_log.values()),list(gpu_log.values())[1:]):require(i['end']<=j['start'],'overlap')
    out=dict(success=success,code=code,parent=PREV,gpu=gpu_log,seconds=round(sum(v['seconds']for v in gpu_log.values()),2),
        independent_path_and_loss=harm,conditional=total,local_only=True)
    dest=D/'final.json'
    if dest.exists():require(read(dest)==out,'audit')
    else:save(dest,out)
    print(out['seconds'],harm,total,sha(dest),flush=True)
if __name__=='__main__':run()
