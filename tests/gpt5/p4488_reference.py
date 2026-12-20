"""Where paired fit diverges from single-record fidelity. Re-pairing and calibration audits."""
from p4488_common import *
import p4488_record as rec,p4488_aligned as pre
ROOT=BASE/'reference';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='cf61fa128c946b7f2a9b1465e2ebff9618846f8f51fe08a440b9461a392d4f8e'
def prior():pre.prior();checkmod(pre,PAR)
def design():
    return protocol(__file__,'reference','单题误差的来源与参照物变化的代价',
       '同属间相减消除了很大的共有误差，不能据此推定四格交互是一条问题内固有的量。',
       '正交分解单题效应的误差。开发组冻结一维增益，计算事后最优幅度上界。固定同一物种，另选同参考色对照，计算不可辨识部分。',
       'Post hoc diagnostic, no forecast tuning or fresh confirmation. Reuse 85 held genera. Squared error '
       'split within each 2x2 and name into grand, species, part and cross components, with 4000 family '
       'resamples. Report single and paired R after scalar dev calibration and upper bound for one free scalar. '
       'Dominance if lower>50% of energy in noninteraction on both. Natural B31..33 top 64 slopes only: '
       'for each A vary B over other held species of same flower reference excluding own genus, require '
       'at least two. Compute expected normalized irreducible variance if B is unobserved uniform in that set, '
       'even allowing all A states. Compare to actual sibling within same genus separately. Does not '
       'bound original protocol or imply model stores dyads. Also report all 4 flower views known and '
       'same-reference paired coverage, no fruit truth. CPU 900s.',
       dict(record=pre.PAR,parent=PAR),['p4488_single.py','p4488_record.py','p4488_predict.py','p4488_aligned.py'])
def run(q,s):save(D/'source.json',dict(record=pre.PAR,grid=digest(q)))
def decomp(x):
    u=x.reshape(-1,2,2,2,11)
    z=np.stack([(u[:,0]+u[:,1])*.5,(u[:,0]-u[:,1])*.5],1)
    return np.stack([(z[:,:,0]+z[:,:,1])*.5,(z[:,:,0]-z[:,:,1])*.5],2)
def compare(q,ix,h):
    flowers=[v for v in q['cases'][ix] if v['field']=='flower' and v['name']=='taxon']
    ref=np.array([v['gold'] for v in flowers]);i=np.arange(len(ref))
    need(np.array_equal(ref,ref[i^1]),'same')
    def collect(l):
        z=np.load(field.D/f'unit{l}.npz');at=np.searchsorted(z['ix'],z['ids'][0])
        g,u=[f64(z[k][ix][:,at]) for k in 'gu']
        def main(x):
            y=x.reshape(-1,2,2,2,field.K).transpose(0,2,1,3,4).reshape(len(i),2,2,-1)
            return (y[:,0]+y[:,1])*.5,(y[:,0]-y[:,1])*.5
        return np.stack([*main(g/(1+np.exp(-g))),*main(u)])
    a,p,u,w=np.concatenate([collect(l) for l in BLOCKS[:3]],-1)
    result=[];varsum=total=0.
    for j,v in enumerate(flowers):
        alt=i[(ref==ref[j])&(i//2!=j//2)]
        if len(alt)<2:continue
        def mix(b):return ((a[j]-a[b])*(w[j]+w[b])+(u[j]-u[b])*(p[j]+p[b]))*.25
        y=mix(alt);m=y.mean(0);actual=mix(j^1)
        variance=float(y.var(0).sum());norm=float((y*y).mean(0).sum())
        near=float(((actual-m)**2).sum())
        varsum+=variance;total+=norm
        result.append(dict(frame=h,species=v['taxon'],reference=int(ref[j]),alternatives=len(alt),
              var=variance,total=norm,vs_sibling=near))
    return dict(n=len(result),fraction=varsum/total,ceiling=1-varsum/total),result
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    log('load',0,3)
    x=np.load(rec.D/'scores.npy');y=center(x);f=fam(q)
    truth=y[:,2]-y[:,0];proxy=y[:,3]-y[:,0]
    alpha=float((truth[:DEV]*proxy[:DEV]).sum()/(proxy[:DEV]**2).sum())
    pred=b.color(x[:,0],q)
    rep=dict(dev_gain=alpha);tab=[];stats=[];counts=[]
    for j,(name,ix) in enumerate(panels()):
        a=truth[ix];p=proxy[ix];e=p-a;d=decomp(e)
        ss=(d**2).sum((3,4))*4
        total=ss.sum((1,2));need(np.allclose(total,(flat(e)**2).sum(1)),'Parseval')
        parts=dict(zip(['grand','species','part','cross'],[ratio(t,total,f) for t in ss.reshape(-1,4).T]))
        non=ratio(total-ss[:,1,1],total,f)
        best=float((a*p).sum()/(p*p).sum())
        r=dict(error=parts,non=non,calibrated=fitstat(a,p*alpha,a*0,f),
             paired=fitstat(cross(a),cross(p)*alpha,cross(a)*0,f),
             best_scale=best,upper=float(1-((a-p*best)**2).sum()/(a*a).sum()),
             rms=float(np.linalg.norm(p)/np.linalg.norm(a)))
        r['reference'],t=compare(q,ix,name);tab.extend(t)
        pick=pred[ix].reshape(-1,2,2,2)[:,0]
        gold=np.array([v['gold'] for v in q['cases'][ix] if v['field']=='flower']).reshape(-1,2,2)
        need(np.all(gold==gold[:,:,:1]),'truth')
        ok=gold==pick;counts.append(ok)
        r.update(known=np.bincount(ok.sum(2).ravel(),minlength=3).tolist(),dyads=int(ok.all((1,2)).sum()))
        for m,g in enumerate(f):
            stats.append(dict(frame=name,family=str(g),genus=q['cases'][DEV+m*8]['genus'],sse=float(total[m]),
               interaction=float(ss[m,1,1]),both=int(ok[m].all(1).sum())))
        rep[name]=r;log(name,j+1,3)
    keep=counts[0]&counts[1]
    rep.update(stable_species=int(keep.all(2).sum()),stable_pairs=int(keep.all((1,2)).sum()),
              all_four=np.bincount((counts[0].sum(2)+counts[1].sum(2)).ravel(),minlength=5).tolist())
    log('done',3,3)
    return rep,tab,stats
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
