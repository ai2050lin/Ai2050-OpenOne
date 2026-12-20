"""Return to the unshifted, unflipped questions. Test the observed natural change between species."""
from p4505_base import *
import p4505_natural as engine,p4505_windows as win
ROOT=BASE/'plain';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='925bb0e9f533c252c2e5e164f647ef1a166fd6552af2051f516edd86c8bbc693'
def prior():prior05();checkmod(win,PAR)
TEST=[[0,'self']]+[[d,k] for d in [1,2,3] for k in ['N','S','C','NV']]+[[2,k] for k in ['NK','early','late']]
def make(d,k):
    n=d if k not in ['S','self'] else 0
    def part(l,j):
        on=k in ['S','C'] or k==j or (k=='early' and l<28) or (k=='late' and l>=28)
        return n^(d if on else 0)
    return [n,n,'base',*[ [part(l,j) for l in range(23,40)] for j in ['NK','NV'] ]]
SPEC=[make(*row) for row in TEST]
def design():
    return plan05(__file__,'plain','撤销花果切换与 B25 提示，直接预测原始花果问题的同属差',
       '若物名读取在原问题中也有作用，直接换名称段可恢复同属两种原始颜色分数差。允许两对头自然计算应优于固定原值。',
       '题面保持原部位。末位入口取接收题。按同属同名型、异名、错配三种来源分别交换 N、S、整段、N 加后文 V。另分开早晚和 K。完全解除两对头约束与固定原值逐项配对。',
       'Exposed follow-up. No part flip, no B25 addition and no head decrement. Primary natural donor minus '
       'original, versus each change at B23-39. R>.75 lower>.60 and gain>=.10 lower>0 vs S-only on single '
       'and double both frames 10/11 native and tail. Free vs pinned gain>=.10 lower>0. Lossless requires '
       'no top disagreement vs donor. Alias retention requires R>.5 signed lower>.5 gain>=.1 lower>0 over '
       'wrong species on species and double plus both-direction nearest matches >=43/85 and stable >=11/21. '
       'Origin pinned P4503 bridge 0 first15 exact U9998 exact tail error <1e-4. Free native matches natural, '
       'free FP32 tail can differ from fixed. 4000 family draws seed4475. CUDA2700s 72MiB.',
       dict(parent=PAR,arms=SPEC,labels=TEST),['p4505_'+k+'.py' for k in ['bank','repair','routing','windows','natural']],True)
def run(q,s):save99(D,q,PAR);engine.trace(D,q,SPEC)
def checks():
    err=en.match(D,[(bridge.D,[(0,0)])])
    z=np.load(D/'scores.npz')['native']
    need(np.array_equal(z[:,0,:15],z[:,1,:15]) and np.array_equal(*np.load(D/'unit.npy')[:,:2].T),'free anchor')
    source=np.load(D/'sources.npy')
    for i,(d,k) in enumerate(TEST):
        for j,l in enumerate(range(23,40)):
            n=0 if k in ['S','self'] else d
            kh=d if k in ['C','S','NK'] or (k=='early' and l<=27) or (k=='late' and l>27) else 0
            vh=kh if k not in ['NV','NK'] else (d if k=='NV' else 0)
            need(((source[2*i:2*i+2,:,j]^n)==np.array([kh,vh])).all(),'part invariant')
    return err
def get(x,d,k):
    i=TEST.index([d,k])
    return x[np.arange(N)^SPEC[i][0],i]
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    ok=jt.rowsets(q);rep=dict(anchor=checks());out=[];data=np.load(D/'scores.npz')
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
    return rep,en.records(D,data),out
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
