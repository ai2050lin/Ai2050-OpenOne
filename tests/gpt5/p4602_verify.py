"""CPU cross-check of family splits, factor kernels, forecast fits and relative metrics."""
from p4602_score import *
import csv
def verify_fit():
    guard();dr=sealed();doc=material62();pairs=doc['pairs']
    plan=jsonread(D/'plan.json');fp=jsonread(D/'forecast.json')
    check(R85/'grad2/local/kernel.npz',fp['source'])
    check(D/'diagnostic.md',jsonread(D/'diagnosis.json')['hash'])
    need(len(set(n.casefold()for p in pairs for v in p['ab']for n in v['names']))==404,'names')
    H=np.load(dr/'kernel.npy').astype(float)
    factors=[np.load(dr/f'{x}.npy',mmap_mode='r')for x in ['a','d']]
    errors=[]
    for i in (0,81,82,100):
        aa,dd=[x[i].reshape(6*doc['width'],-1).astype(float)for x in factors]
        ref=((aa@aa.T)*(dd@dd.T)).reshape(6,doc['width'],6,doc['width']).sum((1,3))
        errors.append(float(np.linalg.norm(ref-H[i][np.ix_(keep,keep)])/np.linalg.norm(ref)))
    need(max(errors)<.001,'rebuild')
    def solve(k,side):
        keep2=[0,6][side];other=6-keep2
        v=[keep2,other,other+1,2,8]
        w=k[np.ix_(v,v)];reg=w.diagonal()*1e-6;reg[0]=0
        r=np.linalg.solve(w+np.diag(reg),[.5,0,0,0,0])
        return k[:,v]@r
    q=np.load(D/'plan.npz');old=np.load(R85/'grad2/local/kernel.npz')['B19D'].astype(float)
    hist=[];cf=[];groups=[]
    for i,p in enumerate(pairs):
        for j in range(2):
            a=solve(H[i],j)[perm[j]]
            cf.append(abs(a-q['oracle'][2,i,j]).max())
            if p['group']==85:
                z=solve(old[p['old']],j)
                h=(z[3]+z[4]-z[9]-z[10])*.5
                hist.append(-h if j else h)
            else:hist.append(np.nan)
            groups.append(p['family']if p['group']==85 else 'external')
    need(groups==fp['fold']and max(cf)<1e-6,'fold')
    a=np.load(dr/'name8.npy').astype(float).reshape(-1,4,5120)
    A=[]
    for u in a:
        w=u@u.T;l=np.sqrt(np.diag(w));w=w/np.outer(l,l)
        for v in [[0,1,2,3],[2,3,0,1]]:
            A.append([w[i,j]for i,j in itertools.combinations(v,2)])
    group=np.array(groups);A=np.array(A);hist=np.array(hist)
    check_y=gap(np.load(D/'forecast.npz')['hs8'][2]).flatten()
    xx=np.empty_like(hist)
    for f in sorted(set(group)):
        test=group==f;train=(~test)&np.isfinite(hist)
        x=(A-A[train].mean(0))/A[train].std(0);mu=hist[train].mean()
        w=np.linalg.lstsq(np.vstack([x[train],np.eye(6)*np.sqrt(10)]),np.r_[hist[train]-mu,np.zeros(6)],rcond=None)[0]
        xx[test]=x[test]@w+mu
    err=float(abs(xx-check_y).max());need(err<1e-7,'forecast')
    return dict(kernelRelative=errors,coeffEffect=float(max(cf)),forecastMax=err,folds=len(set(groups)),names=404)
def verify(tag):
    stats=verify_fit();d=valid62(tag);q=jsonread(d.parent/'offline_plan.json')
    check(D/'plan.json',q['design']['sealed'])
    need(jsonread(D/'plan.json')['time'].replace(' ','T')<jsonread(d/'index.json')['start'][:19],'timing')
    pairs=material62()['pairs'];a=np.load(d/'scores.npy');b0=np.load(D/'grad1/local/base.npy').reshape(-1,16,11)
    v=np.load(D/'relative.npz');r=jsonread(D/'report.json')
    rows=[];clean=np.load(D/'diagnosis.npz')['clean']
    for group in (85,98):
        R=r[str(group)];idx=[i for i,p in enumerate(pairs)if p['group']==group]
        raw={};test=defaultdict(list)
        for i in idx:
            p=pairs[i];new=p['new'];gold=p['gold'];orig=b0[i].argmax(1)
            for side in [0,1]:
                rel=[*range(side*6,side*6+6),*range(6-side*6,12-side*6),12+2*side,13+2*side,14-2*side,15-2*side]
                for j,name in enumerate(arms):
                    scores=a[j,i,side];top=scores.argmax(-1)
                    change=scores.astype(float)-b0[i]
                    margin=(change[:,new]-change[:,gold])[rel]
                    need(abs(margin-v['delta'][j,i,side]).max()<1e-10,'relative')
                    teach=top[rel[0]]==new
                    targetOK=all(top[rel[y]]==new for y in (0,1,3,4,12,13))
                    harm=sum(top[rel[y]]!=orig[rel[y]]for y in (2,5,6,7,8,9,10,11,14,15))
                    raw[j,i,side]=bool(targetOK and not harm)
                    rows.append([group,p['family'],i,p['ab'][side]['id'],p['ab'][1-side]['id'],name,
                        int(clean[i,side]),int(teach),int(targetOK),harm,int(raw[j,i,side]),*margin])
                    if j==2:test[p['family']].append(np.mean(abs(margin[[9,10,14,15]])))
        for j in (6,7,8):
            both=sum(raw[j,i,0] and raw[j,i,1]for i in idx)
            single=sum(raw[j,i,jj]for i in idx for jj in (0,1))
            need(R['strong'][arms[j]]['strict']==dict(single=single,both=both),'strict')
        need(abs(np.mean([np.mean(u)for u in test.values()])-R['local']['multi']['drift'])<1e-9,'drift')
    with (D/'edits.csv').open('w',newline='',encoding='utf8')as f:
        csv.writer(f).writerows([['source','family','pair','teach','neighbor','arm','clean','teachHit','targetAll','damagedOf10','pass',*[f'delta{k}'for k in range(16)]],*rows])
    stats['replicas']=len(rows);stats['scores']=int(a.size)
    save(D/'verified.json',stats);print(stats)
def finalize():
    guard();sealed();valid62('reload1')
    paths=list(Path(__file__).parent.glob('p4602_*.py'))+[x for x in D.rglob('*')if x.is_file() and x!=D/'final.json']
    files={str(x.relative_to(ROOT).as_posix()):sha(x)for x in sorted(paths)}
    save(D/'final.json',dict(phase=4602,scope='local only; check of same run, no independent node',parent=[*parents.values()],files=files))
    for k,h in jsonread(D/'final.json')['files'].items():check(ROOT/k,h)
    print(len(files),sha(D/'final.json'))
if __name__=='__main__':
    if sys.argv[-1]=='pre':print(verify_fit())
    elif sys.argv[-1]=='final':finalize()
    else:verify(sys.argv[-1])
