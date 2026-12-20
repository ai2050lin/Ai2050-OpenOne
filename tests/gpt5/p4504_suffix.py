"""Separate the pre-name+name bank from the same post-name tokens, retaining the original rotary grid."""
from p4504_base import *
import p4504_engine as en,p4504_bank as bank,p4504_routes as rt,p4504_fixed as ds
ROOT=BASE/'suffix';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='22045a30e6c11ef403bcffef94ea07e54b3b89ed7ac782c80dde6204d49e771f'
SUB='763b9904f10c6dce88ba1f8f2ea63340c3fe5d4cfc7f1e8fb1f9b1207ec82ae9'
SPEC=[[e,p,k,h] for e in [0,2] for p in [0,2] for h in [0,2] for k in ['base','trueBoth']]
def prior():prior04();checkmod(ds,PAR);checkmod(rt,SUB)
def design():
    return plan04(__file__,'suffix','从 B23 到末层，单独交换相同后缀的内容与含物名的前段',
       '物种差主要通过重读物名进入。若后缀已承载大部分差异，仅直接交换物名区未必复现。',
       '同属同名型互换，按原名长度套用接收侧旋转位置和掩码。物名之前词、物名后每一词先核对一致。B25 共享位移，B28 与 B30 分不减及两种花果同减。',
       'Exposed. E terminal, N preamble and name with recipient positions, S remaining prefix, P pinned '
       'pairs. Odd terms on g(0), g(fixed), interaction, main R>.50 signed lower>.50 gain>=.10 lower>0 '
       'over complement. Within prior C effect compare N-only or S-only alone against full C swap holding E,P. '
       'Require R>.75 lower>.60 gain>=.10 lower>0 over other. Both species and double, both frames, '
       '10/11, BF16 and FP32 answer tail. Report exact length stratum separately. Pre-specified no-swap '
       'anchors all direct and same-dose (native first15 and B34 U9998 exact, tail error<1e-4). '
       '4000 family draws seed4475. CUDA2700s 72MiB.',dict(parent=PAR,source4=SUB,arms=SPEC),
       ['p4504_'+k+'.py' for k in ['engine','bank','risk','routes','dose','fixed']],True)
def run(q,s):
    save99(D,q,PAR);bank.trace(D,q,SPEC)
def cube(v,d):
    out=[]
    for i in range(16):
        e,n,h,p=[int(bool(i&b))*2 for b in [1,2,4,8]]
        out.append(v[np.arange(N)^n,4*(e^n)+2*(p^n)+(h^n)+d])
    return out
def checks():
    z=[]
    for j,source in enumerate([rt,ds]):
        arms=[]
        for i,(e,p,k,h) in enumerate(SPEC):
            if h or k!=['base','trueBoth'][j]:continue
            b=source.SPEC.index([e,p,k])
            arms.extend([(2*i,2*b),(2*i+1,2*b+1)])
        need(len(arms)==8,'anchors');z.append((source.D,arms))
    return en.match(D,z)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rep=dict(anchor=checks());out=[];m=masks04(q)['2'][:,0,:]
    for title,v,a,b in en.blocks04(np.load(D/'scores.npz')):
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
