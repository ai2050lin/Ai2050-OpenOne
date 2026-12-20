"""Do early readouts identify both names and the right species of a same-color pair?"""
from p4507_base import *
import p4507_probe as probe,p4507_predict as pr
ROOT=BASE/'identity';D=ROOT/'local'
def prior():pr.prior()
def design():
    return plan07(__file__,'identity','天然注意力读取的跨名物种辨别是否超出词形及上下文残差',
        '在固定同属、相同参考花色以及相同部位时，部位词和末位的读入若具备跨名身份选择性，应稳定胜过拼写及末位残差。',
        '相同名称类型、部位、问法只用其他科去均值。逐物种比较正确另一名称与同属另一物种的对应名称。分开测花、果、花减果和同属最优一对一；禁止用真实配对反向纠正评分。',
        'Known plants. No labels in Gram matrices. Primary read and all on flower and part difference separately in both frames. Require 4/4 correct retrievals >=43/85, stable >=11/21, '
        'and >=.10 absolute gain with positive family 95% lower on per-genus average accuracy vs spelling, embedding and E27. Ties <=1e-9 score .5 in individual and zero strict. '
        'Forced pairing and fruit descriptive. Using both names and mismatches for evaluation does not imply a deployable identity resolver. CPU900s 72MiB.',
        dict(probe=pr.parenthash(),methods=pr.METHODS),['p4507_probe.py','p4507_predict.py'])
def run(q,s):save99(D,q,pr.parenthash())
def centered(q,K):
    i=np.arange(N);f=np.tile(fam(q).repeat(8),2)
    group=(i//680)*4+(i%2)+2*((i//4)%2)
    A=((f[:,None]!=f[None,:])&(group[:,None]==group[None,:])).astype(float)
    A/=A.sum(1,keepdims=True)
    need((A[f[:,None]==f[None,:]]==0).all(),'centering')
    M=np.eye(N)-A
    return M@K@M.T
def compare(K):
    d=np.sqrt(np.maximum(K.diagonal(),1e-12))
    s=K/(d[:,None]*d[None,:]);i=np.arange(340)
    margin=s[i,i^1]-s[i,i^3]
    return (np.where(np.abs(margin)<=1e-9,0.,np.sign(margin))*.5+.5).reshape(85,4),margin.reshape(85,4)
def summary(q,acc,base,stable):
    n=acc.mean(1);passed=(acc==1).all(1)
    g={k:ratio(n-a.mean(1),np.ones(85),fam(q)) for k,a in base.items()}
    return dict(strict=int(passed.sum()),known=int(passed[stable].sum()),individual=float(acc.sum()),ties=int((acc==.5).sum()),
         mean=ratio(n,np.ones(85),fam(q)),gain=g,qualified=bool(passed.sum()>=43 and passed[stable].sum()>=11 and all(v[0]>=.1 and v[1]>0 for v in g.values())))
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *args:None
    rep={};out=[];tab=[];ok=jt.rowsets(q);data={}
    for j,(k,K) in enumerate(pr.kernels(q,log)):
        C=centered(q,K)
        for h,fr in enumerate(FRAMES):
            i=np.arange(680);a=i[(i&4)==0]+h*680;b0=a^4
            flower=C[np.ix_(a,a)];fruit=C[np.ix_(b0,b0)]
            d=flower+fruit-C[np.ix_(a,b0)]-C[np.ix_(b0,a)]
            for label,mat in [('flower',flower),('fruit',fruit),('difference',d)]:
                # An identical lexical input carries no part contrast.
                if label=='difference' and k in ['spelling','embedding','N19']:mat=np.zeros_like(mat)
                data.setdefault(fr+'_'+label,{})[k]=compare(mat)
        log('retrieve '+k,j+1,len(pr.METHODS))
    for label,methods in data.items():
        r=rep[label]={};base={k:methods[k][0] for k in ['spelling','embedding','E27']}
        for method,(acc,mar) in methods.items():
            y=r[method]=summary(q,acc,base,ok)
            y['paired']=float((np.where(np.abs(mar.sum(1))<=1e-9,0,np.sign(mar.sum(1)))*.5+.5).sum())
            out.append(dict(target=label,arm=method,individual=y['individual'],strict=y['strict'],known=y['known'],paired=y['paired'],passed=y['qualified']))
        for a,row in enumerate(testrows(q)[:680:8]):
            for d in range(4):
                tab.append(dict(case=label+'_'+str(a)+'_'+str(d),genus=row['genus'],family=row['family'],stable=bool(ok[a]),
                    **{k:float(v[1][a,d]) for k,v in methods.items()}))
    return rep,tab,out
if __name__=='__main__':launch07(ROOT,design,run,score,prior,False)
