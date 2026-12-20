"""At fixed swapped N, restore suffix consistency at independent groups of keys and values."""
from p4505_base import *
import p4505_repair as rp,p4505_bank as bank
ROOT=BASE/'windows';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='0b599ab732236f36ce0e4b082ad393dd74fffe10513cc79b0947919db360b871'
def prior():prior05();checkmod(rp,PAR)
# bit=1 uses the name bank's own suffix for selected read, restoring agreement.
def toggles(i,k):
    return ([] if i&k else bank.EARLY)+([] if i&(k*4) else bank.LATE)
SPEC=[bank.arm(2,2,'base',toggles(i,1),toggles(i,2)) for i in range(16)]
KEYS={1:'earlyK',2:'earlyV',4:'lateK',8:'lateV',3:'early',12:'late',5:'K',10:'V'}
def design():
    return plan05(__file__,'windows','固定物名来源，分别恢复前五层与后十二层中相应后文的键或值',
       '使名称段与后文重新一致时，若补足 V 主导，则直接换 V 应同时修复同属共同项和单题，且移除 V 使误差重现。',
       '以只换物名为起点，四因子开关均保持花果位不变，无头减量。比较单独恢复、互补恢复与真实完整交换，检查原有及新增首位分歧。',
       'Exposed. Factorial bits are B23-27 K,V, B28-39 K,V. Anchor N and C, native first15 and U9998 exact '
       'tail max <1e-4. Target C-N, compare each subset minus N to complement minus N. Predict both endpoints, '
       'single and double changes caused by B25 and common response. Require R>.75 lower>.60 gain>=.10 lower>0 '
       'both frames/precisions 10 and 11. Single and double non-degradation vs N measured on C-self. '
       'For lossless require zero extra and missed winners. Keep equal length and stable subset. '
       '4000 family draws seed4475. CUDA2700s 72MiB.',dict(parent=PAR,arms=SPEC),['p4505_'+k+'.py' for k in ['routing','bank','repair']],True)
def run(q,s):save99(D,q,PAR);bank.trace(D,q,SPEC)
def sourcecheck():
    src=np.load(D/'sources.npy')
    for i in range(16):
        for side in range(2):
            for l in range(23,40):
                bit=side+2*(l>=28)
                expect=2*int((i>>bit)%2==0)+4*int(l in [23,24,26,27])
                need((src[i*2:i*2+2,side,l-23]==expect).all(),'source')
    return en.match(D,[(rp.D,[(0,28),(1,29)]),(sx.D,[(30,24),(31,25)])])
def tops(q,new,ref,mode,rep):
    # Map the name-bank owner back to the original recipient.
    known=jt.rowsets(q)[np.arange(N)%680//8]
    for j,tag in enumerate(['before','after']):
        y=new[mode][np.arange(N)^2,j::2,:11]
        ix=y.argmax(-1)
        ties=(y==y.max(-1,keepdims=True)).sum(-1)>1
        r=rep[mode+'_'+tag]={}
        diff=ix[:,0]!=ix[:,15]
        for k,name in KEYS.items():
            fail=ix[:,k]!=ix[:,15]
            r[name]=dict(need=int(diff.sum()),fixed=int((diff&~fail).sum()),extra=int((~diff&fail).sum()),
                         bad=int(fail.sum()),known=int((fail&known).sum()),ties=int(ties[:,[0,k,15]].any(1).sum()))
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rep=dict(anchor=sourcecheck());out=[];z=np.load(D/'scores.npz')
    ref=rp.merged();m=masks04(q)['2'][:,0,:]
    for mode in ['native','tail32']:tops(q,z,ref,mode,rep)
    for (key,v),(key0,raw) in zip(views05(z),views05(ref)):
        need(key==key0,'source')
        v=v.reshape(N,16,2,-1)[np.arange(N)^2]
        for i,fr in enumerate(FRAMES):
            xx=[views2(v[:,a]-v[:,0],i) for a in range(16)]
            full=xx[-1];baseline=views2(v[:,0]-raw[:,:2],i)
            for kind in ['both','single','common','double']:
                t=full[kind];bk=key+'_'+fr+'_'+kind;r=rep[bk]={}
                for k,name in KEYS.items():
                    p=xx[k][kind];u=xx[k^15][kind]
                    a=r[name]=measure05(q,t,p,u)
                    b=baseline[kind];a['total']=stats99(q,t+b,p+b,b)
                    def sub(x):
                        if kind=='double':return x[m]
                        return x.reshape(85,2,2,2,-1)[np.broadcast_to(m[:,None,None,:],(85,2,2,2))]
                    a['equal']=float(1.-np.sum(sub(t-p)**2)/np.sum(sub(t)**2))
                    out.append(dict(target=bk,arm=name,R=a['R'][0],gain=a['gain'][0],total=a['total']['R'][0],equal=a['equal'],strong=a['strong']))
    return rep,en.records(D,q),out
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
