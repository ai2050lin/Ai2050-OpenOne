"""A diagnostic of additivity; no inferred causal interaction from a single winner."""
from p4505_base import *
import p4505_plain as pl,p4505_repair as rp,p4505_compare as cp
ROOT=BASE/'joint';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='0fa6752740e1f508e73bbc078519d649da83f3ba09e6ac1f016269e7cdb54a78'
SUB='5e60bdac46c57726014c0806ae56b233a01e0911623e3f43208b1cfc3a15ed04'
from p4494_verify import bad
def prior():
    prior05();bad(pl,PAR,'design is not a file');checkmod(cp,SUB);checkmod(rp,cp.PAR);checkmod(win,pl.PAR)
from p4505_plain import win,get
def original(q):
    ok=jt.rowsets(q);rep=dict(anchor=pl.checks());out=[];data=np.load(pl.D/'scores.npz')
    for label,v in views05(data):
        for j,fr in enumerate(FRAMES):
            for tag0 in ['single','double']:
                def getdiff(x,k):
                    a=x[:,0]
                    z=a[np.arange(N)^2] if k=='target' else get(x,2,k)
                    return segment(z-a,j,tag0)
                block='_'.join([label,fr,tag0]);r=rep[block]={}
                free=v[:,1::2];pin=v[:,::2]
                t=getdiff(free,'target');ctrl=getdiff(free,'S')
                for k in ['N','S','C','NK','NV','early','late']:
                    p=getdiff(free,k)
                    a=r[k]=measure05(q,t,p,ctrl)
                    a['pinned']=stats99(q,getdiff(pin,'target'),getdiff(pin,k))['R']
                    a['gainPin']=stats99(q,t,p,getdiff(pin,k))['gain']
                    a['unpin']=bool(a['gainPin'][0]>=.1 and a['gainPin'][1]>0)
                    out.append(dict(target=block,arm=k,R=a['R'][0],gain=a['gain'][0],strong=a['strong']))
            r=rep[label+'_'+fr+'_alias']={}
            for k in ['N','S','C','NV']:
                a=free[:,0];b=get(free,1,k);c=get(free,3,k)
                def metric(x):
                    z=one99(x,j).reshape(85,2,4,-1)
                    return np.sum((z[:,0]-z[:,1])**2,-1)
                passed=(metric(a-b)<metric(a-c)).all(1)
                u=r[k]=dict(matched=int(passed.sum()),known=int(passed[ok].sum()))
                for tag in ['species','double']:
                    w=u[tag]=fit01(q,*[segment(x,j,tag) for x in [a,b,c]])
                    w['qualified']=bool(passed03(w) and u['matched']>=43 and u['known']>=11)
    for mode in ['native','tail32']:
        for arm,k in enumerate(['pin','free']):
            t=data[mode][:,arm::2,:11];x=t.argmax(-1);a=x[:,0];target=a[np.arange(N)^2]
            r=rep[mode+'_'+k]={}
            for name in ['N','S','C','NV','NK','early','late']:
                p=get(x,2,name);bad=p!=target
                ties=get(t,2,name)
                r[name]=dict(need=int((a!=target).sum()),covered=int(((a!=target)&~bad).sum()),
                              extra=int(((a==target)&bad).sum()),bad=int(bad.sum()),known=int(bad[ok[np.arange(N)%680//8]].sum()),
                              ties=int(((ties==ties.max(1,keepdims=True)).sum(1)>1).sum()))
    return rep,en.records(pl.D,q),out

def design():
    return plan05(__file__,'joint','原题的物名与后文能否直接相加，首位反例是否留下可测交互',
      '若旧反例的强抵消主要来自花果错位，修正后 N 与 S 相加预测 C 应改善。原始同属问答单独裁决。',
      '先按 plain 原冻结判据复算采集完整但逐题导出引用对象错误的记录，再保留原题自然头、原题固定头、四层切换后加提示及其旧受污染对照。检验两种部分干预对联合交换的加法近似，另测单元乘积，保留首位。',
      'CPU replay with original plain criteria and original first15/U9998/tail anchors. '
      'Exposed algebraic diagnostic only. Predict C minus self using measured N and S changes added; '
      'R>.90 lower>.80 on single and double vs joint C, both frames, 10/11, both precisions. '
      'Report gain over N, fraction residual, top disagreement with joint and natural donor. '
      'U9998 native separately. No lossless unless zero disagreements. 4000 family draws seed4475 CPU900s 72MiB.',
      dict(parent=PAR,comparison=SUB),['p4505_'+k+'.py' for k in ['bank','routing','repair','compare','windows','natural','plain']])
def run(q,s):save99(D,q,PAR)
def data():
    x=rp.merged()
    for key in ['native','tail32','unit']:
        def get(d):return f64(np.load(d/'unit.npy'))[:,:,None] if key=='unit' else np.load(d/'scores.npz')[key][:,:,:11].astype(float)
        u=get(pl.D)
        for j,label in enumerate(['pin','free']):
            raw=u[:,j::2]
            yield key,label,[raw[:,0]]+[pl.get(raw,2,k) for k in ['N','S','C']]
        old=get(sx.D)
        for mode,v in [('old',old),('fixed',f64(x['unit'])[:,:,None] if key=='unit' else x[key][:,:,:11].astype(float))]:
            yield key,mode,[a[:,1] for a in cp.slices05(v,0)]
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    plain,labels,out=original(q);rep=dict(plain=plain);tab=[];ok=jt.rowsets(q)[np.arange(N)%680//8];i=np.arange(N)
    for mode,task,raw in data():
        a,n,b,c=raw;total=n+b-a;key=mode+'_'+task;r=rep[key]={}
        if mode!='unit':
            scores=dict(self=a,N=n,S=b,C=c,sum=total,peer=a[i^2])
            tops={k:v.argmax(1) for k,v in scores.items()}
            miss=tops['C']!=tops['sum']
            r.update(miss=int(miss.sum()),known=int(miss[ok].sum()),peerBad=int((tops['peer']!=tops['sum']).sum()),
                     ties=int(((total==total.max(1,keepdims=True)).sum(1)>1).sum()))
            for h,row in enumerate(testrows(q)):
                item=dict(case=key+'_'+row['case_id'],noun=row['noun'],known=bool(ok[h]),plainLabel=labels[h]['a1'])
                for k,v in scores.items():item[k]=q['design']['colors'][tops[k][h]];item[k+'_yg']=float(v[h,10]-v[h,4])
                tab.append(item)
        for label,fn in ([('unit',lambda x:x)] if mode=='unit' else [('ten',lambda x:ten(center(x))),('eleven',center)]):
            for j,fr in enumerate(FRAMES):
                for tag in ['single','double']:
                    block=label+'_'+fr+'_'+tag
                    t,p,u=[segment(fn(v-a),j,tag) for v in [c,total,n]]
                    w=r[block]=fit01(q,t,p,u)
                    w['close']=bool(w['R'][0]>.90 and w['R'][1]>.80)
                    out.append(dict(target=key,arm=block,R=w['R'][0],gain=w['gain'][0],close=w['close']))
    if first:cpu_log(D)('done',1,1)
    return rep,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
