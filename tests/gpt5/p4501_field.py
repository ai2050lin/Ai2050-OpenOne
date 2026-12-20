"""Recover per-token BF16 name residuals before and after every attention/MLP write."""
from p4501_base import *
from unittest.mock import patch
ROOT=BASE/'field';D=ROOT/'local';PF=ROOT/'preflight.json'
SIZE=3200
def prior():prior01()
def design():
    init=small.pair.init
    def size(entry,tag,title,hyp,method,rule,q,s,*a,**kw):
        return init(entry,tag,title,hyp,method,rule,q,dict(s,budget_mib=SIZE),*a,**kw)
    with patch.object(small.pair,'init',size):
        plan,q,s=plan01(__file__,'field','逐层保存名称位置注意力和前馈写入的两个真实边界',
          '逐步重建自然归一化与每个词片投影，能同时重建旧分段与末端 V，为同属区分和跨名称定位提供条件。',
          'P4489 只留五段终点缩放投影，P4500 只留四个物名截面。补缺失 BF16 向量，复用四个旧截面，检验每个词片而非只读末位。',
          'Old 1736 inputs. 4926 unique prefix tokens incl dev. CUDA BF16. B0..29 pre and post-attention plus B30 input. '
          'Check exact prefix parity across part, P4500 states and P4489 at target heads. Analytic actual RMS and V projection '
          'relative error below .01 each head on original. Keep native reusable grid to reconstruct token and '
          'mean features, no downstream intervention inferred. No new samples. 3200 MiB, CUDA 2700s.',
          dict(review='2027-01-18',retain='Native name-state evidence for within layer sources, RMS and identity. Rebuild by same q and field.run. Read via state().'),
          [],True,True)
    need(s['budget_mib']==SIZE,'size')
    plan['acquisition']['capture'].update(layers=list(range(31)),boundary='All 5120 name coordinates at each pre-attention and pre-MLP boundary, B0-B29, and B30 input. Reuse P4500 n8 n12 n19 n23.')
    validate_plan(plan);return plan,q,s
def state(k):
    raw=np.load(D/f's{k}.npy')
    if k%2==0 and k//2 in ac.LAYERS:raw=np.vstack([raw,np.load(ac.D/f'n{k//2}.npy')])
    need(raw.shape==(4926,5120),'shape')
    return raw
@threadpool_limits.wrap(limits=3)
def run(q,s):
    t,old,log=wide.runner(D)
    meta0=read(D/'runtime.json');meta0.update(reserve_mib=SIZE);save(D/'runtime.json',meta0)
    save99(D,q,REF01)
    keep,ix,si,pos,n=geom01(q);a=np.load(span89.D/'slots.npz')
    need(np.array_equal(si,a['si']),'token ids')
    ai=t.as_tensor(keep[si],device='cuda');bi=t.as_tensor(a['physical'],device='cuda')
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        batches=[old.inputs(net,q['cases'][j:j+8]) for j in range(0,TOTAL,8)]
        states=[a[0] for a in batches];meta=[a[1:3] for a in batches];del batches
        def record(k,xs):
            z=t.cat(xs);item=z[ai,bi]
            need(t.equal(item,z[ai+4,bi]),'causal visibility')
            x=old.bits(item)
            if k%2==0 and k//2 in ac.LAYERS:
                need(np.array_equal(x[1048:],np.load(ac.D/f'n{k//2}.npy')),'old hidden')
                x=x[:1048]
            np.save(D/f's{k}.npy',x)
            return item
        for l in range(31):
            z=record(2*l,states)
            with net.block(l) as layer:
                if l in HEAD:
                    ref=np.load(span89.D/f'b{l}.npz')
                    ln=layer.input_layernorm;att=layer.self_attn
                    h=HEAD[l]//net.G;sl=slice(128*h,128*(h+1))
                    need(np.array_equal(old.bits(ln(z)),ref['x']) and np.array_equal(old.bits(att.v_proj.weight[sl]),ref['V']),'projection')
                if l<30:
                    mid=[]
                    def take(_,args):mid.append(args[0])
                    with layer.post_attention_layernorm.register_forward_pre_hook(take):
                        for j,(m,r) in enumerate(meta):states[j]=old.apply(layer,states[j],m,r)
                    record(2*l+1,mid);mid.clear()
            log('B'+str(l),l+1,31)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    tab=[];out=[];rep={}
    for l in HEAD:
        raw=np.load(span89.D/f'b{l}.npz')
        x=f64(state(2*l));y=f64(raw['raw'])
        v=ac.direct(x,l,'V')
        gain=(np.mean(x*x,axis=1,keepdims=True)+float(raw['epsilon']))**-.5
        e=np.linalg.norm(v-y,axis=1);r=float(np.linalg.norm(e)/np.linalg.norm(y))
        a=float(np.max(abs(gain/raw['norm']-1)))
        need(r<.01 and a<1e-5,'RMS V')
        rep[str(l)]=dict(error=r,scale=a)
        out.append(dict(head=l,error=r,scale=a))
        for j,val in enumerate(e):tab.append(dict(case=str(l)+'_'+str(j),norm=float(np.linalg.norm(y[j])),error=float(val)))
    return rep,tab,out
if __name__=='__main__':
    with patch.object(wide,'BUDGET',SIZE*2**20):wide.launch(ROOT,design,run,score,prior,True)
