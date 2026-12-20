"""Post hoc: can the same J predict upstream interventions? Compare actual target-head changes and additive proxies."""
from p4494_base import *
import p4494_contest as cc,p4494_reverse as rev
ROOT=BASE/'route';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='80b6271455a8778a327a61021715edc1754d4204336b94360effad571900d1b7'
def prior():cc.prior();checkmod(cc,PAR)
def design():
    return plan94(__file__,'route','浅中层物名扰动传到颜色时，接收导数可以复用到什么范围',
       '固定自然接收态，真实的两头传入量比残差直接相加更能预报 B5–12 及 B20–27 物名扰动造成的颜色双差。',
       '用同题自然 H 重建历史 BF16 施加量并复核剂量，分别代入局部和平均导数。旧大扰动与小扰动分别检验。',
       'No new forward. Match P4489 upstream and symmetric head-dose squares to BF16 replay '
       'rtol 2e-5 atol 1e-10 per arm and row. Ten scores. Large one-sided and odd 2% live MLP '
       'perturbation vs direct sum renormalized at V. Target at each window single and species-part '
       'interaction. Local J applied to actual head changes must reach R>.10 and gain>=.05 lower>0 '
       'vs direct through same J, and separately vs development part mean J with live changes. '
       'Native and FP32 tail separately. Precision comparison diagnostic only. Known families 4000 draws seed4475. '
       'Store vector predictions and errors. CPU 900s 72MiB.',
       dict(contest=PAR),['p4494_margin.py','p4494_contrast.py','p4494_matrix.py','p4494_reverse.py',
                 'p4494_pool.py','p4494_contest.py'])
def bf(x):
    u=x.astype('f').view('uint32')
    return ((u+32767+((u>>16)&1))&np.uint32(0xffff0000)).view('f')
def changes(mod):
    parts=[];stored=[];err=[]
    for l in HEAD:
        x=np.load(cc.D/f'H{l}.npy')[:,None,:]
        d=np.load(mod.D/f'd{l}.npy').transpose(1,0,2)
        dx=bf(x-d)-x
        nom=np.load(mod.D/f'b{l}.npz')['dose'][:,3:]
        act=(dx.astype(float)**2).sum(-1)
        error=rel(act,nom)
        need(np.allclose(nom,act,rtol=2e-5,atol=1e-10),'applied dose '+str(error))
        err.append(error);parts.append(dx);stored.append(-d)
    return np.concatenate(parts,-1).astype(float),np.concatenate(stored,-1).astype(float),err
def run(q,s):save(D/'source.json',dict(parent=PAR,grid=digest(q)))
def readouts():
    large=np.load(upstream.D/'scores.npy')
    small=np.load(prec.D/'precision.npz')
    return [('large',upstream,[('native',large)]),('odd',sym,[(k,small[k]) for k in MODES])]
def pick(a,mod,key,l,raw=False):
    j=key+str(l)
    def get(k):return a[:,mod.idx(k)-(0 if raw else 3)]
    if mod is upstream:return get(j)-a[:,1] if raw else get(j)
    return (get(j+'+')-get(j+'-'))*.5
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    log('start',0,6);rows=crosscheck(q);f=fam(q)
    j=np.load(rev.D/'full.npy').astype(float)
    a=np.stack([j[:DEV][np.arange(DEV)//4%2==p].mean(0) for p in range(2)])
    m=a[np.arange(N)//4%2]
    J=j[DEV:];other=J[rev.contexts(q)['unrelated']]
    r={};out=[];tab=[];data={};cnt=0
    def apply(w,x):return ten(applyJ(w,x[:,None])[:,0])
    for tag,mod,scores in readouts():
        live,nom,err=changes(mod)
        r[tag]={'errors':err}
        for l in (5,20):
            arm=lambda x,k:pick(x,mod,k,l)
            change=arm(live,'live')
            u='norm' if tag=='large' else 'direct'
            feats=dict(local=apply(J,change),direct=apply(J,arm(live,u)),shared=apply(m,change),
                       unrelated=apply(other,change),nominal=apply(J,arm(nom,'live')),wrong=apply(J,arm(live,'wrong')))
            for k,v in feats.items():data[tag+str(l)+k]=v
            for mode,y in scores:
                x=pick(ten(center(y)),mod,'live',l,True)
                for i,frame in enumerate(FRAMES):
                    sl=rowslice(i)
                    rr=r[tag].setdefault(mode,{}).setdefault(frame,{})[str(l)]={}
                    for name,fn in [('single',lambda x:x),('interaction',cross)]:
                        z=fn(x[sl]);p=fn(feats['local'][sl])
                        w=rr[name]={k:fitstat(z,p,fn(v[sl]),f) for k,v in feats.items()}
                        w['passed']=all(w[k]['passed'] for k in ['direct','shared'])
                        out.append(dict(tag=tag,mode=mode,frame=frame,block=l,part=name,
                               **{k:w[k]['simple'][0] for k in feats},passed=w['passed']))
                for i,row in enumerate(rows):
                    tab.append(dict(case=row['case_id'],window=l,tag=tag,mode=mode,
                           error=float(np.linalg.norm(x[i]-feats['local'][i]))))
                cnt+=1;log('read',cnt,6)
    if first:np.savez(D/'pred.npz',**data)
    x=np.load(D/'pred.npz')
    need(all(np.allclose(x[k],v,rtol=1e-7,atol=1e-9) for k,v in data.items()),'pred')
    return r,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
