"""Same species versus same-genus other species, at matched opposite lexical register."""
from p4505_base import *
import p4505_repair as rp,p4505_bank as bank
ROOT=BASE/'alias';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='0b599ab732236f36ce0e4b082ad393dd74fffe10513cc79b0947919db360b871'
def prior():prior05();checkmod(rp,PAR)
NAMES=['none','N','K','NK','V','NV','KV','NKV']
def spec(i,d):
    n=d if i&1 else 0
    return bank.arm(n,n,'base',bank.ALL if (bool(i&2)!=bool(n)) else [],bank.ALL if (bool(i&4)!=bool(n)) else [],donor=d)
SPEC=[spec(i,d) for d in [1,3] for i in range(8)]
def design():
    return plan05(__file__,'alias','固定花果位置后分别用正确异名和同属错名替换物名及后文键值',
       '若某一个来源稳定携带物种身份，真实异名在保留物种差和首位时应优于同属另一物种异名。',
       '每个问题分别换到另一名称类型，交叉物名段与物名后 K、V 来源，末位入口与两对头始终保持接收题天然值。按两物种互选与两个问法评估，不用答案选择候选。',
       'Exposed. Natural head dose. E and P fixed. Replace subset of N, post-name K,V by true alias '
       'or opposite-register same-genus wrong species. Require R>.50 signed lower>.50 gain>=.10 lower>0 '
       'for species and double B25 responses both frames 10/11 and precision modes. Strict 4/4 matches: '
       'each recipient closer to true alias response than wrong, both directions and both species over '
       'flower-fruit response, >=43/85 and >=11/21 stable. Also report winner discrepancies. Check anchors '
       'against P4504 routes for whole prefix and original, first15 native and U9998 exact, tail <1e-4. '
       '4000 family draws seed4475. CUDA2700s 72MiB.',dict(parent=PAR,arms=SPEC),['p4505_'+k+'.py' for k in ['routing','bank','repair']],True)
def run(q,s):save99(D,q,PAR);bank.trace(D,q,SPEC)
def anchors():
    src=np.load(D/'sources.npy');refs=[]
    for j,d in enumerate([1,3]):
        for i in range(8):
            n=d if i&1 else 0
            for k in range(17):
                for side in range(2):
                    expected=(4 if k in [0,1,3,4] else 0)+(d if (i>>(side+1))%2 else 0)
                    u=2*(8*j+i)
                    need(((src[u:u+2,side,k]^n)==expected).all(),'donor')
        for s in [0,1]:refs.extend([(16*j+s,s),(16*j+14+s,10*d+s)])
    return en.match(D,[(rt.D,refs)])
def get(v,i,j):
    return v[np.arange(N)^((1+2*j) if i&1 else 0),8*j+i]
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rep=dict(anchor=anchors());out=[];ok=jt.rowsets(q)
    z=np.load(D/'scores.npz')
    for tag,v,a,b in en.blocks04(z):
        y=v[:,0]
        for i,arm in enumerate(NAMES[1:],1):
            p=get(v,i,0);ctrl=get(v,i,1)
            for j,fr in enumerate(FRAMES):
                key=tag+'_'+fr;r=rep.setdefault(key,{}).setdefault(arm,{})
                def diff(x):
                    u=one99(x,j).reshape(85,2,4,-1)
                    return u[:,0]-u[:,1]
                good=np.all(np.sum(diff(y-p)**2,axis=-1)<np.sum(diff(y-ctrl)**2,axis=-1),axis=1)
                r.update(matched=int(good.sum()),known=int(good[ok].sum()))
                for label in ['species','double']:
                    w=r[label]=fit01(q,*[segment(d,j,label) for d in [y,p,ctrl]])
                    w['transfer']=passed03(w)
                    w['qualified']=bool(w['transfer'] and good.sum()>=43 and good[ok].sum()>=11)
                    out.append(dict(target=key,arm=arm,metric=label,R=w['R'][0],gain=w['gain'][0],matched=r['matched'],
                                    stable=r['known'],qualified=w['qualified']))
    for mode in ['native','tail32']:
        u=z[mode][:,:,:11].reshape(N,16,2,11).argmax(-1)
        rep[mode]={k:dict(trueBad=(get(u,i,0)!=u[:,0]).sum(0).tolist(),wrongBad=(get(u,i,1)!=u[:,0]).sum(0).tolist()) for i,k in enumerate(NAMES)}
    return rep,en.records(D,q),out
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
