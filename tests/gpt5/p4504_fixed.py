"""Hold the subtraction constant between species, or exchange it independently."""
from p4504_base import *
import p4504_engine as en,p4504_routes as rt
from unittest.mock import patch
from types import SimpleNamespace
ROOT=BASE/'fixed';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='763b9904f10c6dce88ba1f8f2ea63340c3fe5d4cfc7f1e8fb1f9b1207ec82ae9'
DOSES=['base','truePart','otherPart','trueBoth','allNames']
SPEC=[[e,p,d] for e in [0,2] for p in [0,2] for d in DOSES[1:]]
BAD='d7b0dea8e9d3127649d8395d5e78cb62abef889c729f5182fb68320f194260f8'
def prior():
    prior04();checkmod(rt,PAR)
    need(file_sha(BASE/'dose'/'local'/'index.json')==BAD,'original dosage stop')
def design():
    return plan04(__file__,'fixed','独立调换头减量来源，再固定同属两种乃至全部四名的减量',
       '固定 B25 平均位移后，若物种效应来自两头的接收状态而非减量，抹去减量中的物种差仍保留原反应和二者交互。',
       '沿用原生接收，独立交叉 B23 前末位、后续前文、两对头天然值、减量来源。对同一物种两部位、两种同一名称类型、四个名称三级共享，直接无减量取上轮。',
       'Exposed. For g=before minus after mean B25, assess g(D) and interaction g(0)-g(D) separately. '
       'D averaged across both species within register or across all four names vs P4503 D pooled across parts. '
       'Compare to D of opposite species and zero-D. Require R>.75 lower>.60 and gain>=.10 lower>0 vs both '
       'for specific recovery, report non-specific recovery apart. Odd terms vs complement including D with '
       'R>.50 signed lower>.50 gain>=.10 lower>0. Both species and double, both frames and precisions 10/11. '
       'Anchors P4503 bridge18/26 U9998 and native first15 exact tail max<1e-4. Family4000 seed4475. '
       'CUDA2700s 72MiB.',dict(parent=PAR,arms=SPEC,failure=BAD,repair='Use original mean rounded once. Check FP32 re-averaging within eps times operand sum. All saved BF16 values exact.'),['p4504_dose.py','p4504_engine.py','p4504_risk.py','p4504_routes.py'],True)
def prepare(l):
    import torch as t
    d=np.load(mix.D/f'd{l}.npy');ref=np.load(mix.D/f'pin{l}.npy')
    x=t.from_numpy(ref[:,0].copy()).view(t.bfloat16).float()
    a=d[mix.idx('truePart')-3];b=d[mix.idx('trueBoth')-3];i=np.arange(N)
    # P4501 formed both means in float64 and then cast each independently. Do not average rounded sub-means for use.
    need(np.array_equal(a,a[i^4]) and np.array_equal(b,b[i^2]) and np.array_equal(b,b[i^4]),'exact pool')
    need(np.all(abs(b-(a+a[i^2])*.5)<=np.finfo('f').eps*(abs(a)+abs(a[i^2]))),'mean bound')
    c=(b+b[i^1])*.5
    need(all(np.array_equal(c,c[i^j]) for j in [1,2,4]),'all equal')
    u=np.stack([np.zeros_like(a),a,a[i^2],b,c],1)
    pin=(x[:,None]-t.from_numpy(u)).to(t.bfloat16).view(t.uint16).numpy()
    for j in [0,1,3]:need(np.array_equal(pin[:,j],ref[:,mix.idx(DOSES[j])]),'pin')
    return pin
def run(q,s):
    save99(D,q,PAR)
    for l in HEAD:np.save(D/f'pin{l}.npy',prepare(l))
    # Only redirect the two selected head inputs. The referenced P4501 files remain unchanged.
    with patch.object(en,'mix',SimpleNamespace(D=D,idx=DOSES.index)):en.trace(D,q,SPEC)
def cubes(v,b0):
    k=np.arange(N);r=[];s=[];g=[];h=[]
    for i in range(16):
        e,c,p,d=[int(bool(i&b))*2 for b in [1,2,4,8]]
        o=4*(e^c)+2*(p^c)
        r.append(v[k^c,o+int(p!=d)])
        s.append(b0[k^c,4*(e^c)+(p^c)])
        if i<8:g.append(v[k^c,o+2]);h.append(v[k^c,o+3])
    return r,s,g,h
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    for l in HEAD:need(np.array_equal(np.load(D/f'pin{l}.npy'),prepare(l)),'rounding')
    rep=dict(anchor=en.match(D,[(bridge.D,[(0,18),(1,26)])]));out=[]
    for (title,v,*_),(title0,v0,*_) in zip(en.blocks04(np.load(D/'scores.npz')),en.blocks04(np.load(rt.D/'scores.npz'))):
        need(title==title0,'aligned')
        r,s0,g,h=cubes(v,v0)
        for label,factor in [('response',0),('interaction',1)]:
            def sub(y):return [z if not factor else b-z for b,z in zip(s0,y)]
            a=sub(r);b=sub(g);c=sub(h)
            start=title+'_'+label
            en.corners(q,a,'ECPD',start,rep,out)
            en.corners(q,b,'ECP',start+'Fixed',rep,out)
            en.corners(q,c,'ECP',start+'All',rep,out)
            for j,fr in enumerate(FRAMES):
                for tag in ['species','double']:
                    key=start+'Keep_'+fr+'_'+tag;z=rep[key]={}
                    t=segment(a[0],j,tag);ctrl=segment(a[8],j,tag)
                    zero=np.zeros_like(t) if factor else segment(s0[0],j,tag)
                    for name,y in [('fixed',b),('all',c)]:
                        p=segment(y[0],j,tag);w=z[name]=fit01(q,t,p,ctrl)
                        w['vsZero']=fit01(q,t,p,zero)['gain']
                        w['recovery']=bool(w['R'][0]>.75 and w['R'][1]>.60)
                        w['passed']=bool(w['recovery'] and all(w[h][0]>=.10 and w[h][1]>0 for h in ['gain','vsZero']))
                        out.append(dict(target=key,arm=name,R=w['R'][0],signed=w['signed'][0],gain=w['gain'][0],passed=w['passed']))
    return rep,en.records(D,q),out
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
