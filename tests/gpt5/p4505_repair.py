"""Replay every defective arm versus a matched new arm. Keep the old unaffected half without recollection."""
from p4505_base import *
import p4505_bank as bank,p4505_routing as src5
ROOT=BASE/'repair';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='9fdd4fad9f0e29b571b7bf821dd2cca7251af4ad5df68a6e5f78067ebde5d030'
SPEC=[bank.arm(e,p,k,bank.ALL,bank.ALL,legacy=not h) for e,p,k,h in sx.SPEC]
def prior():prior05();checkmod(src5,PAR)
def design():
    return plan05(__file__,'repair','逐臂复现旧后文错位，单独修正四层花果位后重判',
       '若先前共同误差来自错误的部位，改正四层来源会改善单题及首位，双差可能变化较小。',
       '在同一次运行中比较原混杂条件与修正条件各十六臂。对原始分数和单元逐项对照，另外十六个原有无错条件复用。逐层逐题核部位和物种，等长时核旋转键，全量核真实读入值。',
       'Exposed correction. Old flags always select opposite species and original part; corrected read other part '
       'at B23,24,26,27 only. Match all 16 defective arms, first15 BF16 and U9998 exactly, tail <1e-4. '
       'Apply original P4504 suffix gates. N-only or S-only vs full C must reach R>.75 lower>.60 gain>=.10 '
       'lower>0 over the other on species and double. Odd terms R>.50 signed lower>.50 gain>=.10 lower>0. '
       'All frames, precisions, 10/11. Separate CPU endpoint and single-response gates. 4000 family draws '
       'seed4475. CUDA2700s 72MiB.',dict(parent=PAR,arms=SPEC),['p4505_bank.py','p4505_routing.py'],True)
def run(q,s):
    save99(D,q,PAR);bank.trace(D,q,SPEC)
def checks():
    src=np.load(D/'sources.npy')
    for i,(e,p,d,h) in enumerate(sx.SPEC):
        for j in range(17):
            expect=6 if h and j in [0,1,3,4] else 2
            need((src[2*i:2*i+2,:,j]==expect).all(),'source '+str((i,j)))
    return en.match(D,[(sx.D,[(i,i+4) for i in range(32) if not (i&4)])])
def merged():
    out={}
    for mode in ['native','tail32','unit']:
        def get(d):return np.load(d/'unit.npy') if mode=='unit' else np.load(d/'scores.npz')[mode]
        x=get(sx.D);y=get(D)
        x[:,np.arange(32)&4!=0]=y[:,np.arange(32)&4!=0]
        out[mode]=x
    return out
cube=sx.cube
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rep=dict(anchor=checks());out=[];m=masks04(q)['2'][:,0,:]
    for title,v,a,b in en.blocks04(merged()):
        g=cube(v,0);h=cube(v,1)
        for k,x in [('direct',g),('shared',h),('interaction',[s-t for s,t in zip(g,h)])]:
            en.corners(q,x,'ENSP',title+'_'+k,rep,out)
            for j,fr in enumerate(FRAMES):
                for tag in ['species','double']:
                    key=title+'_'+k+'Only_'+fr+'_'+tag;r=rep[key]={}
                    def change(i):return segment(x[0]-x[i],j,tag)
                    t=change(6)
                    for name,i in [('N',2),('S',4)]:
                        p=change(i);z=r[name]=fit01(q,t,p,change(i^6))
                        z['passed']=bool(z['R'][0]>.75 and z['R'][1]>.60 and z['gain'][0]>=.10 and z['gain'][1]>0)
                        mask=m[:,None,:] if tag=='species' else m
                        for label,mm in [('equal',mask),('unequal',~mask)]:
                            z[label]=float(1.-np.sum((t-p)**2*mm[...,None])/np.sum(t*t*mm[...,None]))
                        out.append(dict(target=key,arm=name,R=z['R'][0],signed=z['signed'][0],gain=z['gain'][0],passed=z['passed']))
    return rep,en.records(D,q),out
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
