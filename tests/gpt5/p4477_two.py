"""Exploratory equal-size dual dictionaries. Two names vs two orders, at fixed B34 input."""
import p4477_address as a
from p4477_address import (p,n,r,BASE,need,read,save,check_write,file_sha,HUES,src,execute,logger,
    parent,HERE,lines,b,np,threadpool_limits,make,ci,f64)
ROOT=BASE/'two';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='7c99a09b841871199b100c5aa8b39bae202ef199296ed155f1feccedfbe3dafb'
RULE=('Post hoc fixed-state only. On each source train 680 B34 rows: both orders one name, vs both names '
 'one order. Evaluate OTHER two views jointly, four directions. In both-name condition compare metadata-given '
 'alias (diagnostic only), automatic top one by frozen hs32WD fit only to same-order training views, and intentionally '
 'wrong same-genus sibling. No color labels in keys. Continuous minimum norm dual superposition, train target '
 'two unit responses, remainder zero. Leakage gate .10 maximum other/own train and own >=.50 per withheld view. '
 'Require both tests at once. Compare automatic vs supplied and rephrase, same-color dyads all directions >=25% '
 'for local signal. Reference metadata never available in automatic matching; no answer-conditioned intervention. '
 'CPU 900s 1GiB. Not a blind assessment, real parameter update, output efficacy or capacity.')
def design():
    return make(__file__,'two','P4477 同样两种表述预算下双名称与双顺序的局部保护上限比较',
      '第二个锚点若覆盖另一名称，比只覆盖提问顺序更能保护未参与计算的近邻。',
      '同一批末位输入，一次只看两个视图，同预算双顺序、自动异名、已知异名和同属错配控制。',RULE,p.data(),
      dict(ref=REF,seed=4475),['p4477_natural.py','p4477_predict.py','p4477_address.py'],False,[32,34],
      'Local response dual of x*SiLU(g), not a weight change; exposed inputs.')
def prior():
    need(file_sha(a.D/'index.json')==REF,'first')
    b.prior(a);b.prior(n)
@threadpool_limits.wrap(limits=3)
def run(q,s):
    log=logger(D,900);log('start',0,4)
    x,g,y,_=a.raw();u=x*g[:,:,None]
    v=r.unit(y-y.mean(1,keepdims=True))
    T={};audit=[];names=len(g[0]);idx=np.arange(names);selectors=[]
    for i in range(4):
        # Whitening is fit per view, never on either of the withheld views.
        w=r.decor(v[[i,i^2]]);cos=w[0]@w[1].T
        wd=r.density(cos[None])[0]
        need(((wd==wd.max(1,keepdims=True)).sum(1)==1).all(),'ties')
        assign=wd.argmax(1);selectors.append(assign.tolist())
        for j in [1,2]:
            A=np.vstack([u[i],u[i^j]])
            free=[i^3,i^(3^j)]
            gram=A@A.T
            k=np.linalg.solve(gram,A)
            err=float(np.max(abs(k@A.T-np.eye(2*names))))
            need(err<1.e-6,'dual')
            audit.append(dict(i=i,training=i^j,test=free,error=err,condition=float(np.linalg.cond(gram))))
            mapping={'twoOrders':idx} if j==1 else {'twoNames':idx,'auto':assign,'sibling':idx^1}
            for label,selected in mapping.items():
                direction=k[:names]+k[names+selected]
                T.setdefault(label,[]).append(np.stack([direction@u[h].T for h in free]))
        log('fits',i+1,4)
    save(D/'fit.json',dict(audit=audit,selectors=selectors))
    np.savez(D/'cross.npz',**T)
def score(q,s,first):
    rows=q['cases'];ix=np.array(read(D/'fit.json')['selectors'])
    names=np.array([v['noun'] for v in rows]).reshape(-1,4,2).transpose(1,0,2).reshape(4,-1)
    same=np.array([v['panel']=='same' for v in rows[::8]])
    family=np.array([v['family'] for v in rows[::8]])
    n=ix.shape[1];i=np.arange(n);stats=[];rep={};tab=[];out={}
    for label,data in np.load(D/'cross.npz').items():
        own=data[:,:,i,i].min(1)
        peak=abs(data);peak[:,:,i,i]=0;spill=peak.max((1,3))
        ok=(own>=.5)&(spill<=.1)
        out[label]=ok
        for key,m in [('all',same|~same),('same',same),('diff',~same)]:
            j=np.repeat(m,2)
            def num(y):return int(y[:,j].sum())
            v=dict(group=key,method=label,n=int(j.sum()*4),own=num(own>=.5),protected=num(spill<=.1),
                joint=num(ok),med=float(np.median(own[:,j])),peak=float(np.median(spill[:,j])),
                all8=int(ok[:,j].reshape(4,-1,2).all((0,2)).sum()),correct_assignment=num(ix==i),
                joint_right=num(ok&(ix==i)),joint_wrong=num(ok&(ix!=i)))
            stats.append(v);rep[key+'_'+label]=v
        for d in range(4):
            for h in range(n):
                t=rows[h//2*8+2*d+h%2]
                tab.append(dict(case=t['case_id'],method=label,panel=t['panel'],anchor=t['noun'],expected=names[d^2,h],
                    inferred=names[d^2,ix[d,h]],own_min=float(own[d,h]),other_max=float(spill[d,h]),joint=bool(ok[d,h])))
    rep['same_pass']=bool(rep['same_auto']['all8']>=.25*same.sum())
    for key in ['twoOrders','auto','sibling']:
        rep['oracle_minus_'+key]=ci((out['twoNames'].astype(float)-out[key]).reshape(4,-1,2).mean((0,2)),family)
    return rep,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
