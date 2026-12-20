"""Use P4469 verification digest for the parent, then check its path child. No original run was opened."""
import p4471_early as e
from p4471_early import BASE,read,need,file_sha,src,execute,br,tr,b,g,h
ROOT=BASE/'paths';PF=ROOT/'preflight.json';D=ROOT/'local'
def prior():
    need(file_sha(h.BASE/'verified_all.json')==e.REF and file_sha(g.BASE/'verification.json')==h.REF,'parent')
    need(file_sha(g.D/'index.json')==read(g.BASE/'verification.json')['stages']['path']['index'],'child')
    for mod in [g,tr,tr.n,br]:b.prior(mod)
def design():
    q=e.data();s=dict(arms=e.ARMS,ref=e.REF,ref69=h.REF,seed=4440)
    return e.make(__file__,'paths','P4471 核对总清单及下级索引后，分离早层两支与末位 H6 和 9998',
      '检验物名与部位的作用如何在原模型中形成。','B5–12 两支联合的完整输出作用优于错位对照。',
      '等长变量位置分别换自然分支，下游完整重算，比较同色损伤。',e.RULE,q,s,[])
if __name__=='__main__':
    e.D=D
    execute(src.arguments(),ROOT,design,e.run,e.score,prior,True,8)
