"""Natural point derivatives and fixed res23 at the original receiver. No new model run."""
from p4501_base import *
ROOT=BASE/'receiver';D=ROOT/'local';PF=ROOT/'preflight.json'
def prior():prior01()
def design():
    return plan01(__file__,'receiver','固定前层预报的传入，比较真实回放在不同接收态的导数误差',
       '同一 Dhat 的模型回放效应需要本题接收端，替换为同属同名型、真异名、另一部位或同题改写的 J 会分别损失预测能力。',
       'P4494 只对自然方向和异名排序，P4500 没有固定预测向量交换接收端。按同一题同一向量逐项比较原生和高精尾段。',
       'Exposed Qwen3-14B. R target base minus actual res23 replay, also compare actual V replacement. '
       'Predict response with unchanged P4500 res23 vector. Compare own J vs congener, alias, other part, '
       'wording and unrelated J plus estimated J and part intercept. R>.1 and gain>=.05 lower>0 for '
       'each listed swap separately on species and doubles both frames both precisions. No causal claim '
       'from derivatives. Omitting B34 or terminal self attention only diagnostic. '
       '4000 bootstrap by family seed4475. CPU900s 72MiB.',dict(arm='res23'))
def run(q,s):save99(D,q,REF01)
def estimates(q):
    J,H,d,g,*_=raw00(q);x=read01()
    need(np.array_equal(x.astype('f'),np.concatenate([np.load(rp.D/f'd{l}.npy')[rp.idx('res23')-3] for l in HEAD],1)),'D')
    dev=j10(np.load(rev94.D/'full.npy')[:DEV].astype(float))
    part=np.arange(N)//4%2
    mu=np.stack([dev[part[:DEV]==p].mean(0) for p in [0,1]])[part]
    a={k:act(J[j],x) for k,j in fixes(q).items()}
    a.update(estimated=act(H,x),prior=act(mu,x))
    for k in ['no34','noS']:
        a[k]=act(j10(np.load(rev94.D/(k+'.npy'))[DEV:].astype(float)),x)
    return a
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    log('start',0,3);a=estimates(q);rep={};tab=[];out=[]
    for i,mode in enumerate(['native','tail32']):
        for arm in ['res23','v']:
            y=real01(mode,arm)
            for k,fn in metrics00():
                tag=mode+'_'+arm+'_'+k;r=rep[tag]={}
                t=fn(y);p={key:fn(z) for key,z in a.items()}
                for key,z in p.items():
                    v=r[key]=fit01(q,t,p['own'],z)
                    out.append(dict(target=tag,other=key,own=v['R'][0],R=v['simple'][0],gain=v['gain'][0],low=v['gain'][1],high=v['gain'][2],passed=v['passed']))
                tab.extend(rows00(q,tag,t,p,list(p)))
        log(mode,i+2,3)
    return rep,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
