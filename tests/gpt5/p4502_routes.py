"""P4502. Three crossed recipient channels at the same true or forecast pooled direction."""
from p4502_base import *
import p4502_network as nw,p4502_warning as warn
ROOT=BASE/'routes';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='35dc4b0c54106c68f919fa69ae2fcebbd66e7c5445ac2173ea061641e220fe4b'
SOURCES=['base','truePart','predPart']
ARMS=[(a,b&1,(b>>1)&1,b>>2) for a in SOURCES for b in range(8)]
ANCHORS=[(i*8,a) for i,a in enumerate(SOURCES)]
KEYS={1:'entry',2:'prefix',4:'pins',7:'joint'}
def prior():prior02();checkmod(warn,PAR)
def design():
    return plan02(__file__,'routes','同剂量分开 B28 前末位、后续读前文与两个头对的天然输出',
      '花果共用相同头减量时，末位在 B28 之前已有的部位信号足以主导花果及属内双差。备择为晚层重读、头对原值或交互。',
      '交换 B28 输入末位、B28–39 每层其余位置 K V、B28 和 B30 两头及相邻头原值，三项各自独立。保留末位自身 K V 计算。分解八种状态下减量引起的效应。',
      'Exposed. Holding desired D identical within part pairs. For F=base minus treated, '
      'd=flower minus fruit or this difference for species A minus B. Odd Walsh terms entry, prefix, pins, joint. '
      'Dominant if projection lower>.5 and R>.10 and R gain>=.05 lower>0 over every other term, both '
      'contrasts, frames, 10 and 11 scores, precisions and pooled true and predicted. Exchange all three must '
      'reproduce swapped natural and pooled anchors exactly first15 native and max <1e-4 tail. '
      'Full states from prior phases, only new last-position interventions retained. 4000 draws by family seed4475, CUDA2700s 72MiB.',
      dict(parent=PAR,arms=list(map(list,ARMS))),['p4502_network.py','p4502_warning.py'],True)
def run(q,s):
    save99(D,q,PAR)
    for a in SOURCES[1:]:need(np.array_equal(delta02(a),sp02(delta02(a))),'pooled')
    nw.replay(D,q,ARMS,ANCHORS)
def decompose(a):
    return {name:sum((-1)**((b&k).bit_count())*a[:,b] for b in range(8))/8 for k,name in KEYS.items()}
def fits(q,t,p):
    z={}
    for k,v in p.items():
        a=z[k]=fit01(q,t,v,np.zeros_like(t))
        a['controls']={j:stats99(q,t,v,u)['gain'] for j,u in p.items() if j!=k}
        a['dominant']=bool(a['R'][0]>.10 and a['signed'][1]>.5 and all(g[0]>=.05 and g[1]>0 for g in a['controls'].values()))
    return z
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    raw,err=nw.compare(D,ANCHORS);rep=dict(anchor=err);out=[];tab=[]
    log=cpu_log(D) if first else lambda *a:None
    unit=f64(np.load(D/'unit.npy'))[:,:,None]
    for mode in ['native','tail32','unit']:
        x=unit if mode=='unit' else raw[mode][:,:,:11].astype(float)
        for i in range(24):
            y=sp02(x[:,i^7])
            need(np.max(abs(x[:,i]-y))<1e-4 if mode=='tail32' else np.array_equal(x[:,i],y),'exchange')
            if mode=='native':need(np.array_equal(raw[mode][:,i,:15],sp02(raw[mode][:,i^7,:15])),'full scores')
        for space,v in ([('z',x)] if mode=='unit' else [('ten',ten(center(x))),('eleven',center(x))]):
            for start,a in ANCHORS[1:]:
                F=v[:,:8]-v[:,start:start+8]
                for j,fr in enumerate(FRAMES):
                    for tag in ['part','double']:
                        target=mode+'_'+a+'_'+space+'_'+fr+'_'+tag
                        u=segment(F,j,tag);t=u[:,0];p=decompose(u)
                        need(np.max(abs(sum(p.values())-t))<1e-4,'partition')
                        r=rep[target]=fits(q,t,p)
                        for k,z in r.items():out.append(dict(target=target,arm=k,R=z['R'][0],signed=z['signed'][0],passed=z['dominant']))
        log(mode,['native','tail32','unit'].index(mode)+1,3)
    tops=raw['native'][:,:,:11].argmax(-1)
    for i,r in enumerate(testrows(q)):
        tab.append(dict(case=r['case_id'],noun=r['noun'],**{a+str(b):q['design']['colors'][tops[i,j+b]] for j,a in ANCHORS for b in range(8)}))
    return rep,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
