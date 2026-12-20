"""Forecast observed normalized donor effects, retaining opposite-register competitors."""
from p4500_base import *
import p4500_ledger as ledger
ROOT=BASE/'alias';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='2ed922724ffc714e9a67ea739ce54c8d693cadd56d1e4b467e70982f0ccab726'
def prior():prior00();checkmod(ledger,PAR)
def design():
    return plan00(__file__,'alias','用前层信息预测换成真别名和同色近邻后，哪个更接近原来的颜色干预',
    'B11 内容与末位 hs23 预报的十色差能分辨两次干预哪次更接近原干预。真实别名未必更近。',
    '复用 P4491 实际响应，核验逐头等长，限定同部位同框架反词形，区分标签、实测胜者、分数预测。对照实测 D 或实测 J。',
    'No new runs. Exposed data. Predict native and FP32-tail aliasN and otherN minus own V intervention '
    'ten-hue effects, plus paired difference. R>.10, gain>=.05 lower>0 over zero for each. Winner accuracy '
    '>=.60 and gain>=.05 lower>0 vs always-alias and head distance both frames, both precisions. '
    'Ties half, strict all 16 per genus. 4000 family draws seed4475, CPU900s 72MiB.',
    dict(ledger=PAR),['p4500_ledger.py'])
def run(q,s):save99(D,q,PAR)
def delta(d,idx):
    z=d.reshape(N,2,128)
    return (np.linalg.norm(z,axis=2,keepdims=True)*unit0(z[idx])-z).reshape(N,-1)
def shifts(q,J,H,d,g):
    ids=matched.donors(q)[:,[0,2]].T
    def made(t,a):
        return np.stack([act(t,delta(a,k)) for k in ids],1)
    return dict(main=made(H,g),givenJ=made(J,g),givenD=made(H,d),both=made(J,d),
                distance=np.stack([delta(g,k) for k in ids],1))
def gap(v):return (v[:,1]**2-v[:,0]**2).sum(-1)
def truth(mode):
    raw=ten(center(np.load(live.D/'scores.npz')[mode]))
    return np.stack([raw[:,live.idx('v')]-raw[:,live.idx(k)] for k in ['aliasN','otherN']],1)
@threadpool_limits.wrap(limits=4)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    log('begin',0,3)
    J,H,d,g,*_=raw00(q)
    p=shifts(q,J,H,d,g)
    z={};summary=[];tab=[]
    gaps={k:gap(v) for k,v in p.items()};gaps['always']=np.ones(N)
    for i,m in enumerate(['native','tail32']):
        y=truth(m);w=gap(y)
        hit={k:.5+.5*np.sign(w)*np.sign(v) for k,v in gaps.items()}
        strict=lambda v:int(np.sum((v.reshape(2,85,8)>0).all((0,2))))
        z[m]=dict(alias16=strict(w),correct16=strict(hit['main']-.5),ties=int((w==0).sum()))
        for j,fr in enumerate(FRAMES):
            c=lambda v:cluster(q,one99(v,j))
            a=z[m][fr]=dict(hit={k:c(v) for k,v in hit.items()},
                 gain={k:c(hit['main']-hit[k]) for k in ['always','distance']},effects={})
            for name,idx in [('alias',0),('rival',1),('diff',2)]:
                view=lambda v:one99(v[:,idx] if idx<2 else v[:,0]-v[:,1],j)
                a['effects'][name]={k:stats99(q,view(y),view(v)) for k,v in p.items() if k!='distance'}
            a['passWin']=bool(a['hit']['main'][0]>=.60 and all(v[0]>=.05 and v[1]>0 for v in a['gain'].values()))
            a['passEffect']=bool(all(v['main']['passed'] for v in a['effects'].values()))
            summary.append(dict(frame=fr,mode=m,**{k:v[0] for k,v in a['hit'].items()},**{k:v['main']['R'][0] for k,v in a['effects'].items()}))
        for j,r in enumerate(testrows(q)):
            tab.append(dict(case=m+'_'+r['case_id'],noun=r['noun'],alias=testrows(q)[j^1]['noun'],other=testrows(q)[j^3]['noun'],
                 observed=float(w[j]),trueNorm=float(np.linalg.norm(y[j,0])),rivalNorm=float(np.linalg.norm(y[j,1])),
                 **{k:float(v[j]) for k,v in gaps.items()}))
        log(m,i+2,3)
    return z,tab,summary
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
