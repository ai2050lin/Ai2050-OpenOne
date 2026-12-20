"""Check grouped contrasts in the actual crossing. Track neuron 9998 without another sweep."""
from p4501_base import *
import p4501_cross as cr
ROOT=BASE/'joint';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='eebf8c27a14d4b10c54c032503d818b19ff0df1777afdc55417ef4b66dfb9ac3'
def prior():prior01();checkmod(cr,PAR)
def design():
    return plan01(__file__,'joint','物种和部位分别来自哪里，核对全部色组、稳定花基线和 B34 单元响应',
      '接收端部位项在整组双差上占多数，物种两侧共同参与。保留白色和跨精度后仍应成立。',
      '将四因素实际干预按坐标分组，另从保存的 B34 第 9998 单元和同题输出读取相同对照，只作响应定位。',
      'After cross. Matched double difference vs averaging output over one factor, on ten centered, '
      'eleven centered, and single unit response. Require part from receiver signed share lower>.75 '
      'and R>.60 both frames both color choices, true, estimated, equal and 2 precisions. For species '
      'require both signed shares lower>.20. Report sign reversals, all flower stable 21 separately; '
      'unit not a necessity claim. 4000 draws seed4475, CPU900s 72MiB.',
      dict(cross=PAR),['p4501_receiver.py','p4501_cross.py'])
def run(q,s):save99(D,q,PAR)
def effects():
    raw=np.load(cr.D/'scores.npz')
    for m,x in raw.items():
        a=center(x);a=a[:,:1]-a
        yield m+'10',ten(a)
        yield m+'11',a
    u=f64(np.load(cr.D/'unit.npy'))
    need(u.shape==(N,len(cr.ARMS)),'unit shape')
    yield 'unit9998',(u[:,:1]-u)[:,:,None]
def rowsets(q):
    rows=testrows(q)
    gold=np.array([x['gold'] for x in rows if x['field']==rows[0]['field']])
    top=np.load(cr.D/'scores.npz')['native'][:,0,:11].argmax(1)
    ok=(top.reshape(2,85,2,4)[:,:,0]==gold.reshape(2,85,4)).all((0,2))
    need(ok.sum()==21,'baseline')
    return ok
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    tab=[];rep={};out=[];stable=rowsets(q);f=fam(q)
    for i,(fmt,x) in enumerate(effects()):
        for arm in ['pred','actual','equal']:
            for j,fr in enumerate(FRAMES):
                tag=fmt+'_'+arm+'_'+fr
                a,b0,c,d=[dbl(one99(x[:,cr.idx(arm+'_'+u)],j)) for u in cr.S[:4]]
                names=dict(receiverPart=(a+c)/2,signalPart=(a-c)/2,receiverSpecies=(a+b0)/2,signalSpecies=(a-b0)/2)
                r=rep[tag]={}
                den=dot00(a,a);y=flat(a)
                cases=np.flatnonzero(stable)
                for name,v in names.items():
                    w=r[name]=fit01(q,a,v,np.zeros_like(a));proj=dot00(a,v)
                    w['negative']=int((proj<0).sum())
                    w['stableShare']=float(proj[cases].sum()/den[cases].sum())
                    w['stableR']=float(1-dot00(v-a,v-a)[cases].sum()/den[cases].sum())
                    out.append(dict(target=tag,source=name,signed=w['signed'][0],lower=w['signed'][1],upper=w['signed'][2],
                           R=w['R'][0],negative=w['negative'],stable=w['stableShare'],stableR=w['stableR']))
                r['partPass']=bool(r['receiverPart']['signed'][1]>.75 and r['receiverPart']['R'][0]>.60)
                r['bothSpecies']=bool(min(r[k]['signed'][1] for k in ['receiverSpecies','signalSpecies'])>.20)
                for u,row in enumerate(names0(q)):
                    tab.append(dict(case=tag+'_'+str(u),genus=row['genus'],stable=bool(stable[u]),den=float(den[u]),
                      **{k:float(y[u]@flat(v)[u]) for k,v in names.items()}))
        log(fmt,i+1,5)
    return rep,tab,out
def names0(q):return names(q)[:340:4]
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
