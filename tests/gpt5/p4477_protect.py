"""Can a disjoint pilot population protect a different question order? No actual weight modifications."""
import p4477_two as two
from p4477_two import a,p,n,r,BASE,need,read,save,check_write,file_sha,HUES,src,execute,logger,parent,HERE,lines,b,np,threadpool_limits,make,ci,f64
ROOT=BASE/'protect';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='1fc777c7f586d06742d2bbb250b7c29979f6499d1a7e300f20a1aa7fbf5989c3'
RULE=('Post hoc. Project out order shifts from the 8 pilot genera only, same 680 training anchors as twoNames '
 'or auto, still no test-order query used in construction. True 32 pilot name order contrasts, vs roll by one '
 'coordinate, two view means, or null all 64 pilot rows. Verify exact self and source protection. Evaluate '
 'both held orders in target source direction, both origin aliases separately. Deduplicate symmetric directions '
 'for supplied alias; report unique species BOTH order success and genus BOTH species jointly. Same thresholds '
 'min own >=.5 and peak others <=.1 jointly. Earlier twoNames control. Main directional increment +.05 vs '
 'no nuisance AND roll lower CI >0 (family bootstrap); negative if below. No color answers or parameter update. '
 'Exploratory method diagnosis on exposed sample only. CPU900s disk1GiB.')
def design():
    return make(__file__,'protect','P4477 用独立试跑属的顺序差异校正异名局部保护',
        '限制方向对无关物种的问序扰动，可降低双名局部串扰。','固定旧算法和同样 680 条训练约束，只从试跑批定义附加限制。',RULE,
        read(n.D/'questions.json'),dict(seed=4475,ref=REF),['p4477_natural.py','p4477_predict.py','p4477_address.py','p4477_two.py'],False,
        [32,34],'Post hoc. Natural normalized terminal features, only linear response.')
def prior():
    need(file_sha(two.D/'index.json')==REF,'parent')
    b.prior(two);b.prior(n)
@threadpool_limits.wrap(limits=3)
def run(q,s):
    log=logger(D,900);log('start',0,10)
    X,G,_,_=a.raw();U=X*G[:,:,None];h=len(U[0])
    u=np.load(n.D/'pilot_address.npz');gate=f64(u['gate'])
    sample=p.pool(f64(u['x'])*(gate/(1+np.exp(-gate)))[:,None])
    pilot={v['genus'] for v in q['cases'] if v['stage']=='pilot'}
    need(len(pilot)==8 and not pilot&{v['genus'] for v in q['cases'] if v['stage']=='main'},'separation')
    diff=sample[::2]-sample[1::2];v=diff.reshape(-1,X.shape[-1])
    controls=dict(base=v[:0],shift=v,roll=np.roll(v,1,axis=1),mean=diff.mean(1),pilot=sample.reshape(-1,X.shape[-1]))
    idx=np.arange(h);sel=np.array(read(two.D/'fit.json')['selectors']);K={};audit=[]
    for it,(key,V) in enumerate(controls.items()):
        for i in [0,1]:
            Z=np.vstack([U[i],U[i+2],V])
            k=np.linalg.solve(Z@Z.T,Z)[:2*h]
            err=abs(k@Z.T-np.eye(2*h,len(Z))).max()
            need(err<1e-6,'fit')
            audit.append(dict(control=key,order=i,error=float(err)))
            out=(k@np.vstack([U[i^1],U[(i+2)^1]]).T).reshape(2*h,2,h)
            for label in ['twoNames','auto']:
                tag=label+'_'+key
                values=K.setdefault(tag,np.zeros((4,2,h,h)))
                for j in [i,i+2]:
                    offset=0 if j==i else h
                    picked=idx if label=='twoNames' else sel[j]
                    z=out[idx+offset]+out[picked+h-offset]
                    values[j]=z.transpose(1,0,2)[::-1 if j==i else 1]
            log(key,it*2+i+1,10)
    for label in ['twoNames','auto']:
        need(np.max(abs(K[label+'_base']-np.load(two.D/'cross.npz')[label]))<1e-7,'replay')
    save(D/'fit.json',audit);np.savez(D/'conditions.npz',**K)
def score(q,s,first):
    rows=[v for v in q['cases'] if v['stage']=='main']
    fam=np.array([v['family'] for v in rows[::8]]);same=np.array([v['panel']=='same' for v in rows[::8]])
    stats=[];tab=[];report={};ok={}
    for label,data in np.load(D/'conditions.npz').items():
        i=np.arange(data.shape[-1]);own=data[:,:,i,i].min(1)
        other=abs(data);other[:,:,i,i]=0;peak=other.max((1,3))
        passed=(own>=.50)&(peak<=.10)
        if label.startswith('twoNames'):need(np.array_equal(passed[:2],passed[2:]),'symmetry')
        ok[label]=passed.reshape(4,-1,2)
        for group,m in [('all',same|~same),('same',same),('diff',~same)]:
            x=ok[label][:,m]
            result=dict(group=group,method=label,n=int(x.size),directional=int(x.sum()),
                distinct_both=int(x.all(0).sum()),dyads=int(x.all((0,2)).sum()),species=int(m.sum()*2),
                median=float(np.median(own[:,np.repeat(m,2)])),peak=float(np.median(peak[:,np.repeat(m,2)])))
            stats.append(result);report[group+'_'+label]=result
        for j in range(4):
            for h in i:
                row=rows[h//2*8+2*j+h%2]
                tab.append(dict(id=row['case_id'],method=label,min_own=float(own[j,h]),max_other=float(peak[j,h]),passed=bool(passed[j,h])))
    for mode in ['auto','twoNames']:
        inc={}
        for control in ['base','roll']:
            inc[control]=ci((ok[mode+'_shift'].astype(float)-ok[mode+'_'+control]).mean((0,2)),fam)
        report[mode]=dict(gains=inc,passed=all(x[0]>=.05 and x[1]>0 for x in inc.values()))
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
