"""Read-only numerical checks and trigger-free reproducibility manifest. Local only."""
from p4545_base import *
from p4545_baseline import inspect_route
from p4545_route import NAMES
from p4545_bypass import ARMS2
import re
TAGS='panel discover rank match baseline effects cross contrast bypass tail'.split()
def readrows(stage,name):
    with (D/stage/'local'/(name+'.csv')).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def logs(tag):
    d=D/tag/'local';rt=read(d/'runtime.json')
    require(rt['plan']==sha(d.parent/'offline_plan.json')and rt['offline']and rt['receipt']is None,'offline')
    lines=(d/'output.log').read_text(encoding='utf8').splitlines()
    require(' start 'in lines[0]and (' done ' in lines[-1] if tag!='route' else 'scored 5128/5808'in lines[-1]),'logs')
    vals=lambda k:[float(re.search(' '+k+'=([0-9.]+)',s)[1])for s in lines]
    rec=read(d/'index.json')
    return dict(start=rec['start'],end=rec['end'],lastLogged=vals('elapsed_s')[-1],
                peak=max(vals('peak_MiB')),shared=max(vals('shared_MiB')))
def audit():
    print(now(),'file checks',flush=True)
    check_write(D,32*2**20);prev()
    idx={};fail=dict(route=inspect_route())
    failed=D/'reconcile/local';receipt=read(failed/'index.json')
    fail['reconcile']=sha(failed/'index.json')
    require(fail['reconcile']==read(D/'baseline/offline_plan.json')['design']['firstFailure']and
       receipt['state']=='failed'and receipt['error'].rstrip().endswith('dimensions')and receipt['files']==files(failed)
       and sha(failed.parent/'offline_plan.json')==receipt['plan'],'failed reconcile')
    for name in TAGS:
        idx[name]=verify(name);p=read(D/name/'offline_plan.json')
        require(all(idx[k]==v for k,v in p['dependencies'].items()) and p.get('failedSource',fail['route'])==fail['route'],'links')
        require(p['snapshot']==read(SRC44/'routes/offline_plan.json')['snapshot'] and p['receipt']is None,'model')
    require(read(D/'baseline/local/report.json')['raw']==fail['route'],'raw receipt')
    log={s:logs(s)for s in ['discover','route','bypass']}
    require(all(a['end']<=b['start']for a,b in zip(log.values(),list(log.values())[1:])),'no overlap')
    X,ix,u,j,ids,start,end,tok,before,same=roster45()
    r=np.arange(5808);meta0=X['meta'];gold=meta0['gold'][ix]
    raw=np.load(D/'route/local/path.npz');z=np.load(D/'bypass/local/final.npz')
    expected=np.load(X['d']/'scores.npz')['scores'][ix,0,:15]
    require(np.array_equal(expected,raw['native'][:,0])and np.array_equal(raw['native'][:,:2],z['native'][:,:2]),'F and W')
    require(np.array_equal(np.load(D/'route/local/h40.npy',mmap_mode='r'),np.load(D/'bypass/local/h40.npy',mmap_mode='r')[:,:2]),'readout')
    ctrl=np.load(D/'match/local/match.npz');wrong=ctrl['wrong'];ok=ctrl['ok']
    require((gold[wrong]==gold[r^1]).all() and (meta0['genus'][ix[wrong]]==meta0['genus'][ix]).all(),'metadata')
    for rr in [r,r^1]:require((meta0['subject'][ix[wrong[ok]]]!=meta0['subject'][ix[rr[ok]]]).all(),'third')
    require(np.array_equal(raw['native'][~ok,17],raw['native'][~ok,1]),'masked placeholder')
    print(now(),'recompute primary and matched effects',flush=True)
    path=0;transfer=0;answers=0
    for stage,key,v,names,targets in [('effects','effects',raw,NAMES,dict(R=1)),('tail','scores',z,ARMS2,dict(KV=5,donor=-1,prefix=15))]:
        data=readrows(stage,key);counts=readrows(stage,'answers')if stage=='effects'else data
        def mapping(rows):return {(s['mode'],s['pool'],s['reg'],s['order'],s['subset'],s['arm']):s for s in rows}
        stats=mapping(data);loss=mapping(counts)
        for mode in ['native','read']:
            allout=v[mode][:,:,:11].astype(float)
            for scope,sel in [('primary',r<413*8),('same',r>=413*8)]:
                for reg in [0,1]:
                    for o in [0,1]:
                        for pick,mask in [('all',np.ones(5808,bool)),('aligned',same),('distinct',~same)]:
                            rows=np.flatnonzero(sel&mask&(r%8//4==reg)&(r%4//2==o))
                            g=meta0['genus'][ix[rows]];_,inv,n=np.unique(g,return_inverse=True,return_counts=True)
                            def norm(y):return (np.var(y,axis=-1)/n[inv]).sum()
                            a=allout[rows];C=a.argmax(-1);C[(a==a.max(-1,keepdims=True)).sum(-1)>1]=-1
                            for k,arm in enumerate(names):
                                if arm=='wrongV':continue
                                loc=mode,scope,str(reg),str(o),pick,arm
                                for col,target in targets.items():
                                    T=allout[rows^1,0]if target<0 else a[:,target]
                                    val=1-norm(a[:,k]-T)/norm(a[:,0]-T)
                                    require(abs(val-float(stats[loc][col]))<1.e-9,'R '+str(loc));path+=1
                                lost=((C[:,0]==gold[rows])&(C[:,k]!=C[:,0])).sum()
                                require(int(loss[loc]['lost'])==lost,'harms');answers+=1
    # Independent leave-family-out re-fit by explicit slicing instead of subtracting held-family sums.
    for stage,key,v,names in [('cross','cross',raw,NAMES),('tail','transfer',z,ARMS2)]:
        records=readrows(stage,key)
        for entry in records:
            if entry['subset']!='all' or entry['mode']not in ['native','read']or entry['pool']!='primary' or entry['arm']not in ['W','KV','naturalPrefix','top32']:continue
            if entry.get('target','W')!='W':continue
            a=np.arange(413)*8+int(entry['reg'])*4+int(entry['order'])*2
            f=meta0['family'][ix[a]];g=meta0['genus'][ix[a]]
            _,inv,n=np.unique(g,return_inverse=True,return_counts=True);w=1/n[inv]
            y=center(v[entry['mode']][:,:,:11].astype(float));k=names.index(entry['arm'])
            def change(rows,i):
                t=y[rows,i]-y[rows,0];u=y[rows^1,i]-y[rows^1,0]
                return (t-u)*.5 if stage=='tail' else np.concatenate([t,u],axis=1)
            x=change(a^4,k);target=change(a,1 if stage=='cross'else k)
            val=0.
            for fam in set(f):
                h=f==fam
                slope=np.sum(w[~h]*dot(x[~h],target[~h]))/np.sum(w[~h]*sq(x[~h]))
                val+=np.sum(w[h]*sq(target[h]-slope*x[h]))
            require(abs(1-val/np.sum(w*sq(target))-float(entry['R']))<1.e-10,'fold');transfer+=1
    code={n.name:sha(n) for n in sorted(HERE.glob('p4545_*.py'))}
    record=dict(success=idx,failures=fail,code=code,parent=PREV,gpu=log,
        validated=dict(scores=path,losses=answers,transfer=transfer),primary_subjects=int(len(set(meta0['subject'][ix[:413*8]]))),
        subjects=int(len(set(meta0['subject'][ix]))),archived=False,independent_node=False)
    dest=D/'final.json'
    if dest.is_file():require(read(dest)==record,'manifest')
    else:save(dest,record)
    print(now(),record['validated'],record['subjects'],sha(dest),flush=True)
if __name__=='__main__':audit()
