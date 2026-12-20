"""Can a B11 selector associate two names of the same plant among same-flower neighbors?"""
from p4497_base import *
import p4497_forecast as pred,p4497_native as nm
ROOT=BASE/'identity';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='34877750604757f45d2207cb0395c281e0b73f09b19fc5faa2413a845a32834e'
def prior():nm.prior();checkmod(nm,PAR)
def design():
    plan,q,s=plan97(__file__,'identity','B11 名单能否在同花色的两种植物间找回同一物种的另一个名字',
      '如果名单携带可用的跨名身份，对同属同花色的两种植物，真异名应比另一物种的异名更常被选中并去掉更多真实作用。',
      '不改名单。比较每题同种与异种的重合、B11 乘积变化量、传入与颜色。要求双目标、双名、双问法一起核验。',
      'Known 85 genera. Same-type other wording vs same-type sibling as descriptive positive control '
      '(sibling within current frame). Cross-name test separately true alternate vs sibling alternate in '
      'same wording. Unweighted average selected-set overlap by aligned token center, compared to token '
      'set Jaccard. Direct product energy removed. For V and native scores combine two parts, smaller '
      'SSE from all-frozen B11. Pairwise ranking per name, ties half; average per genus. Require '
      'rank>=.65 and gain>=.05 lower>0 vs token Jaccard and half on each form, then strict 8/8 '
      'no ties on >=50% genera for a usable cross-name key in each of selector, product, V and native. '
      'Report subset with matched token lengths and subset where reference flowers all correct; no '
      'selection or post-hoc exclusion. Multi-token alignment remains a confound. 4000 draws by family '
      'seed4475. No new model data, no identification by colors. CPU 900s 72MiB.',
      dict(native_parent=PAR),['p4497_forecast.py','p4497_dense.py','p4497_precision.py','p4497_pool.py','p4494_verify.py','p4497_native.py'])
    plan['acquisition']['capture'].update(targets=['B11/U7112','B28/H6','B30/H5'])
    validate_plan(plan);return plan,q,s
def run(q,s):save(D/'source.json',dict(grid=digest(q),parent=PAR))
def compare(q,first):
    ix,sizes,_=panel(q);rr=names(q);a=np.arange(len(rr))
    with np.load(pred.D/'units.npz') as z:sets=z['ids'][:,1:1025]
    with np.load(nm.D/'clamp.npz') as z:
        energy=z['squared'][:,:,0].astype(float);row,col=z['token'].T
    raw=np.load(nm.D/'scores.npy')
    target=np.array([r['gold'] for r in rr])
    correct=(raw.reshape(-1,2,4,*raw.shape[1:])[:,0,:,1,:11].argmax(-1).ravel()==target)
    v=np.concatenate([np.load(nm.D/f'd{l}.npy') for l in HEAD],-1).astype(float)
    mode=dict(V=v,native=ten(center(raw[:,2:])))
    offsets=sizes.cumsum()-sizes
    words=[set(r['ids'][i] for i in r['spans']['N']) for r in rr]
    def pool(x,r):return np.bincount(r,weights=x,minlength=680)
    signs={}
    logs=cpu_log(D) if first else lambda *a:None
    for j,(key,donor) in enumerate([('alias',a^1),('falseAlias',a^3),('frame',(a+340)%680),('sibling',a^2)]):
        pos=offsets[donor[row]]+((2*col+1)*sizes[donor[row]])//(2*sizes[row])
        # Exact intersection counts, one lookup per token/unit. No score threshold.
        overlap=np.empty(len(row))
        for start in range(0,len(row),256):
            sl=slice(start,start+256)
            active=np.zeros((len(row[sl]),17408),bool)
            which=np.arange(len(active))[:,None]
            active[which,sets[sl]]=True
            overlap[sl]=active[which,sets[pos[sl]]].sum(1)
        n=nm.idx(key)
        signs[key]=dict(token=np.array([len(t&words[d])/len(t|words[d]) for t,d in zip(words,donor)]),
          sets=pool(overlap,row)/(sizes*1024.),product=pool(energy[:,n],row)/np.maximum(pool(energy[:,nm.idx('freeze')],row),1.e-20))
        for k,y in mode.items():
            def e(i):return pool(((y[:,i]-y[:,nm.idx('freeze')])**2).sum(1),ix)
            signs[key][k]=1-e(n)/np.maximum(e(0),1.e-20)
        logs(key,j+1,4)
    return signs,correct
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    w,c=compare(q,first);sz=panel(q)[1].reshape(2,85,2,2)
    eqLen=(sz[:,:,0]==sz[:,:,1]).all((0,2));ok=c.reshape(2,85,4).all((0,2))
    f=fam(q);out=[];z=dict(eligible=int(ok.sum()),matched=int(eqLen.sum()))
    tab=[dict(case=v['case_id'],noun=v['noun'],correct=bool(c[i]),**{k+'_'+m:float(x[i]) for k,data in w.items() for m,x in data.items()})
         for i,v in enumerate(names(q))]
    for task,true,false in [('crossName','alias','falseAlias'),('sameName','frame','sibling')]:
        z[task]={}
        def rank(k):return (.5+.5*np.sign(w[true][k]-w[false][k])).reshape(2,85,4)
        baseline=rank('token')
        for k in w[true]:
            r=z[task][k]={}
            acc=rank(k);both=(acc==1).all((0,2))
            r.update(strict=int(both.sum()),matched=int(both[eqLen].sum()),eligible=int(both[ok].sum()))
            for i,fr in enumerate(FRAMES):
                def rate(x):return ratio(x.mean(-1),np.ones(85),f)
                p=rate(acc[i]);d=rate(acc[i]-baseline[i]);gain=rate(acc[i]-.5)
                valid=bool(p[0]>=.65 and d[0]>=.05 and d[1]>0 and gain[1]>0 and both.mean()>=.5)
                r[fr]=dict(accuracy=p,gain=d,vsChance=gain,passed=valid)
                out.append(dict(task=task,stage=k,frame=fr,accuracy=p[0],lo=p[1],hi=p[2],vsToken=d[0],low=d[1],strict=r['strict'],
                    matched=r['matched'],correctFlower=r['eligible'],passes=valid))
    return z,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
