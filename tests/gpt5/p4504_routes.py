"""Same part shift with four names, swapping early state, prefix and pinned natural heads."""
from p4504_base import *
import p4504_engine as en,p4504_risk as bad4
ROOT=BASE/'routes';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='b02ef378761cd649dc6bf5d27b464fdfb4fcb7af06e5238f6a0d7fc3fa8823e8'
SPEC=[[e,p,'base'] for e in range(4) for p in range(4)]
def prior():prior04();checkmod(bad4,PAR)
def design():
    return plan04(__file__,'routes','同一花果信号下，分离 B23 之前末位、后续前文和两对天然头，含跨名对照',
        '物种差主要来自后续再读前文。若有稳定跨名通道，调入同种异名应优于同属异名错配。',
        '不施加头减量。四层切换保留。接收前文包含自身位置、掩码和后续层。B25 同科外均值在四名间固定。以接收行坐标重组完整三因素反事实。',
        'Exposed. Primary = response to B25 mean. E terminal before B23, C prefix, P two natural head pairs. '
        'Odd factorial terms sum to species contrast. Main vs complement R>.50 signed lower>.50 gain>=.10 lower>0 '
        'for both species and species x part contrasts, both frames, ten and eleven, BF16 and tail32. Require '
        'same thresholds for replacing source(s) by true alias against wrong congener opposite register, on original '
        'species contrast. Identity requires both tests. Same length subgroup descriptive. Endpoints before and '
        'after are controls. P4503 bridge 2/10 anchors native first15 and B34 U9998 exact, tail <1e-4. '
        '4000 family draws seed4475. CUDA2700s 72MiB.',dict(parent=PAR,arms=SPEC),['p4504_engine.py','p4504_risk.py'],True)
def run(q,s):
    save99(D,q,PAR);en.trace(D,q,SPEC)
def cube(v,d):
    out=[]
    for i in range(8):
        e,c,p=[int(bool(i&b))*d for b in [1,2,4]]
        out.append(v[np.arange(N)^c,4*(e^c)+(p^c)])
    return out
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rep=dict(anchor=en.match(D,[(bridge.D,[(0,2),(1,10)])]));out=[]
    for i,(title,v,a,b) in enumerate(en.blocks04(np.load(D/'scores.npz'))):
        for name,y in [('response',v),('before',a),('after',b)]:
            en.corners(q,cube(y,2),'ECP',title+'_'+name,rep,out)
        x=cube(v,1);w=cube(v,3)
        for j,fr in enumerate(FRAMES):
            for tag in ['species','double']:
                t=segment(x[0],j,tag)
                key=title+'_alias_'+fr+'_'+tag;r=rep[key]={}
                for h,k in enumerate(['E','C','EC','P','EP','CP','ECP'],1):
                    z=r[k]=fit01(q,t,segment(x[h],j,tag),segment(w[h],j,tag))
                    z['passed']=passed03(z)
                    out.append(dict(target=key,arm=k,R=z['R'][0],signed=z['signed'][0],gain=z['gain'][0],passed=z['passed']))
    return rep,en.records(D,q),out
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
