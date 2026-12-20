"""P4502. White-versus-rest projection and replication of actual winner transfers."""
from p4502_base import *
import p4502_transfer as tr,p4502_stability as st
ROOT=BASE/'white';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='51dadaa75944960dfc4a8d41eb20d2615cee9c24c56f43bad4988de0f55d9147'
SUB='222e705de94b843ab369ac54c673d9627a3c7b0f18c095560d56f5e8192d4394'
def prior():prior02();checkmod(tr,PAR);checkmod(st,SUB)
def design():
    return plan02(__file__,'white','B34 单元 9998 的原模型双向效应是否集中于白色竞争',
      '以同一批双向干预直接测单列效应，有多少沿白色相对于其余十色的方向，有多少在十色内部。检验首位交换能否跨精度保持。',
      '对已完成的原模型双向置换分数做正交分解，比较全层、单列、错位和余列。分开总体效应、共用引起的小分歧与跨精度同向改变。',
      'Exposed post hoc after 10 vs 11. Total and gap assessed separately. On part and double all modes, '
      'frames and directions require white share lower>.5 and share excess >=.20 lower>0 vs rolled unit and '
      'rest, white R>.10 gain >=.05 lower>0 over rolled unit. Exact transfers both directions at both '
      'precisions counted only on same ordered change. Report third colors and counterexamples. '
      '4000 cluster draws seed4475, CPU900s 72MiB.',dict(parent=PAR,stability=SUB),
      ['p4502_network.py','p4502_warning.py','p4502_stability.py','p4502_block.py','p4502_transfer.py'])
def run(q,s):save99(D,q,PAR)
def white(x):
    a=center(x)
    w=a[...,9:10]*np.sqrt(11/10)
    need(np.allclose((a*a).sum(-1),(ten(a)**2).sum(-1)+(w*w).sum(-1),atol=1e-8),'orthogonal')
    return w
def energy(q,y):
    num=dot00(white(y),white(y));den=dot00(y,y)
    _,ix=np.unique(fam(q),return_inverse=True);n=ix.max()+1
    b=np.random.default_rng(4475).integers(0,n,(4000,n))
    def draws(v):return np.bincount(ix,weights=v)[b].sum(1)
    return np.r_[num.sum()/den.sum(),draws(num)/draws(den)]
def ci(v):return [float(v[0]),*np.quantile(v[1:],[.025,.975]).tolist()]
def simultaneous(q,z,p):
    def top(x):return x[:,:,:11].argmax(2)
    a,b=map(top,[z['native'],z['tail32']])
    ap=a[:,p]!=a[:,2];bp=b[:,p]!=b[:,2]
    ok=ap&bp&(a[:,p]==b[:,p])&(a[:,2]==b[:,2])
    result={}
    for k in tr.TYPES:
        def both(t):return (t[:,tr.index(p,k,0)]==t[:,2])&(t[:,tr.index(p,k,1)]==t[:,p])
        pair=both(a)&both(b);w=(a[:,p]==9)|(a[:,2]==9)
        result[k]=dict(overlap=int(ok.sum()),viaWhite=int((w&ok).sum()),transferred=int((ok&pair).sum()),
                     transferredWhite=int((ok&pair&w).sum()),nativeWhite=int((both(a)&ap&w).sum()),native=int((both(a)&ap).sum()))
    return result

@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    need(q['design']['colors'][9]=='white','order')
    raw=np.load(tr.D/'scores.npz')
    rep=dict(winners={k:simultaneous(q,raw,p) for p,k in enumerate(tr.LABELS)})
    out=[];tab=[]
    log=cpu_log(D) if first else lambda *a:None
    for i,mode in enumerate(['native','tail32']):
        x=center(raw[mode])
        for j,fr in enumerate(FRAMES):
            for p,name in enumerate(tr.LABELS):
                for d in [0,1]:
                    e={k:x[:,p]-x[:,tr.index(p,k,d)] if not d else x[:,tr.index(p,k,d)]-x[:,2] for k in tr.TYPES}
                    for tag in ['part','double']:
                        block='_'.join([mode,name,fr,str(d),tag])
                        y=segment(x[:,p]-x[:,2],j,tag)
                        vec={k:segment(v,j,tag) for k,v in e.items()}
                        w={k:energy(q,v) for k,v in vec.items()}
                        share={k:ci(t) for k,t in w.items()}
                        gain={k:ci(w['unit']-w[k]) for k in ['rollunit','rest']}
                        z=fit01(q,white(y),white(vec['unit']),white(vec['rollunit']))
                        ok=bool(share['unit'][1]>.5 and all(s0[0]>=.2 and s0[1]>0 for s0 in gain.values()) and
                                z['R'][0]>.1 and z['gain'][0]>=.05 and z['gain'][1]>0)
                        rep[block]=dict(share=share,gain=gain,white=z,passed=ok)
                        out.append(dict(target=block,R=z['R'][0],control=z['simple'][0],passed=ok,**{k:b0[0] for k,b0 in share.items()}))
                    for h,r in enumerate(testrows(q)[680*j:680*(j+1)],680*j):
                        tab.append(dict(case='_'.join([mode,name,str(d),r['case_id']]),noun=r['noun'],
                          **{k:float(white(v[h])[0]) for k,v in e.items()}))
        log(mode,i+1,2)
    return rep,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
