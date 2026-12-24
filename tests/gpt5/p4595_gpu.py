"""Offline paired intervention. No mask edits, one prefix, matched absolute indices."""
from p4593_gpu import Trial,cat,cpu,t,F
from p4595_panel import *
import sys
names95='AA AB BA BB A0 B0 0A 0B 00 RQ RM'.split()
q95=[0,0,1,1,0,1,.5,.5,.5,0,0]
m95=[0,1,0,1,.5,.5,0,1,.5,0,0]
def read95(s):
    panel=jsonread(D/'panel.json')
    check(D/'protocol.md',panel['protocol']);check(P89/'pool.json',panel['pool'])
    check(Path(__file__).with_name('p4595_panel.py'),panel['panelCode'])
    return panel[s]['rows'],panel[s]['cases']
class Run(Trial):
    def __init__(self,p,d):
        _,old,self.log=b.entry(d)
        part='test' if p['stage'].startswith('test')else 'dev'
        rr,cases=read95(part);self.rows=rr
        W=self.W=max(len(r['ids'])for r in rr)
        for z in cases:
            a,w=[rr[z[j]]for j in 'ab']
            need(a['ids'][:5]==w['ids'][:5] and a['ids'][-7:]==w['ids'][-7:] and a['end']==w['end'] and a['family']==w['family'],'paired')
        ten=lambda x:t.tensor(x,device='cuda')
        self.a=ten([z['a']for z in cases]);self.b=ten([z['b']for z in cases])
        self.end=ten([r['end']for r in rr]);self.I=t.arange(len(rr),device='cuda')
        self.pos=t.arange(W,device='cuda')[None]
        self.name=(self.pos>=5)&(self.pos<self.end[:,None])
        self.at=self.end[:,None]+t.arange(7,device='cuda')
        self.net=net=old.Stream(p['snapshot']);net.net.requires_grad_(False)
        net.net.model.norm.float();self.hues=p['choices']
        self.colors=net.net.lm_head.weight[ten(sum(self.hues,[]))].float().contiguous()
        net.net.lm_head.to_empty(device='meta')
        if part=='dev':
            ids=sorted({i for r in rr+read95('test')[0] for i in r['ids']})
            np.savez(d/'embed.npz',ids=ids,E=cpu(net.net.model.embed_tokens(ten(ids)).float()))
        self.x=net.net.model.embed_tokens(ten([r['ids']+[0]*(W-len(r['ids']))for r in rr])).float()
        net.net.model.embed_tokens.to_empty(device='meta')
        self.angle=net.rope(self.x[:1],self.pos)
    def qkv(self,L,x,angle):
        a=L.self_attn;u=L.input_layernorm(x)
        def proj(p,n):return p(u).reshape(*u.shape[:2],n,128)
        q=a.q_norm(proj(a.q_proj,40)).transpose(1,2)
        k=a.k_norm(proj(a.k_proj,8)).transpose(1,2)
        return (*self.net.rotate(q,k,*angle),proj(a.v_proj,8).transpose(1,2))
def diff(x):return x.square().flatten(1).sum(-1).sqrt()
def err(a,z):return (diff(a-z)/diff(z).clamp_min(1.e-8)).amax()
def dose(a,z):return ((diff(a)-diff(z)).abs()/diff(z).clamp_min(1.e-6)).amax()
@t.inference_mode()
def execute(p,d):
    r=Run(p,d);x=r.x;I=r.I;A=r.a;B=r.b;n=len(A)
    sw=lambda u:t.tensor(u,device='cuda')
    qt=sw(q95)[None,:,None,None];mt=sw(m95).repeat(n)
    ia=A.repeat_interleave(11);ib=B.repeat_interleave(11)
    arms=t.arange(len(ia),device='cuda')%11
    steps={};rec=[];doses=[];mass=[]
    for l in range(40):
        with r.net.block(l) as L:
            L.float().requires_grad_(False)
            def finish(u,h):
                y=u+L.self_attn.o_proj(h.transpose(1,2).reshape_as(u))
                return y+L.mlp(L.post_attention_layernorm(y))
            if l in [8,20,26,32]:
                steps[f'm{l}']=cpu(r.scores(x[I,r.end-1]))
                steps[f'q{l}']=cpu(r.scores(x[I[:,None],r.at]))
            if l==20:
                qa=x[A[:,None],r.at[A]];qb=x[B[:,None],r.at[B]]
                state=t.lerp(qa[:,None],qb[:,None],qt)
                state[:,9]=qa+(qb-qa).roll(199,-1)
                doses.append(dose(state[:,9]-qa,qb-qa))
                state=state.flatten(0,1)
                del qa,qb
            kv=[]
            for ix0 in I.split(32):
                u=x[ix0];q,k,v=r.qkv(L,u,r.angle)
                if l>=20:kv.append(t.stack([k,v]))
                h=F.scaled_dot_product_attention(q,k.repeat_interleave(5,1),v.repeat_interleave(5,1),is_causal=True)
                x[ix0]=finish(u,h)
            if l>=20:
                keys=t.cat(kv,1);del kv
                totals=[]
                for start in range(0,len(ia),96):
                    sl=slice(start,start+96);a=ia[sl];w=ib[sl];at=r.at[a]
                    u=state[sl]
                    angle=tuple(z[0,at] for z in r.angle)
                    q,k,v=r.qkv(L,u,angle)
                    left=keys[:,a];right=keys[:,w]
                    mix=t.lerp(left,right,mt[sl][None,:,None,None,None])
                    rand=arms[sl]==10
                    mm=r.name[a][None,:,None,:,None]
                    mix[:,rand]=left[:,rand]+(right[:,rand]-left[:,rand]).roll(31,-1)
                    delta=(mix-left)*mm
                    if start==0:
                        doses.append(dose(delta[:,rand].transpose(0,1),((right-left)*mm)[:,rand].transpose(0,1)))
                    mix=t.where(mm,mix,left)
                    mix.scatter_(3,at[None,:,None,:,None].expand(2,-1,8,-1,128),t.stack([k,v]))
                    kk,vv=mix.repeat_interleave(5,2).unbind(0)
                    visible=r.pos[:,None,None,:]<=at[:,None,:,None]
                    h=F.scaled_dot_product_attention(q,kk,vv,attn_mask=visible)
                    if l in (20,25,31,39):
                        prob=((q@kk.transpose(-1,-2))*L.self_attn.scaling).masked_fill(~visible,-t.inf).softmax(-1)
                        totals.append((prob*r.name[a,None,None,:]).sum(-1).mean(1))
                    state[sl]=finish(u,h)
                del keys
                if totals:mass.append(cpu(cat(totals).reshape(n,11,7)))
                st=state.view(n,11,7,-1)
                rec.append(t.stack([err(st[:,j].flatten(0,1),x[idx[:,None],r.at[idx]].flatten(0,1)) for j,idx in [(0,A),(3,B)]]))
                if l in (25,31,39):steps[f'y{l+1}']=cpu(r.scores(st[:,:,-1]))
        r.log(f'B{l}',l+1,41)
    y=steps['y40'];full=cpu(r.scores(x[I,r.end+6]))
    replay=abs(y[:,[0,3]]-full[np.stack([cpu(A),cpu(B)],1)]).max()
    rec=cpu(t.stack(rec));doses=cpu(t.stack(doses))
    np.savez(d/'trace.npz',**steps,rec=rec,doses=doses,full=full,mass=mass)
    print('replay relative, scores, dose',rec.max(),replay,doses.max(),flush=True)
    need(np.isfinite(y).all() and rec.max()<.0002 and replay<.0003 and doses.max()<.001,'numeric gate')
    r.log('done',41,41)
def validate95(tag):
    root=D/tag;dr=root/'local';p=jsonread(root/'offline_plan.json');j=jsonread(dr/'index.json')
    need(p['phase']==4595 and p['parent']==PRE93 and p['offline'] and j['state']=='completed'and p['snapshot']==ix['snapshot'],'stage')
    check(root/'offline_plan.json',j['plan'])
    for k,v in p['code'].items():check(Path(__file__).with_name(k),v)
    for k,v in p['design']['docs'].items():check(D/k,v)
    for k,v in j['files'].items():check(dr/k,v)
    return dr
def start95(tag):
    guard95();p=initial82(tag)
    need(p['snapshot']==ix['snapshot'] and p['choices']==ix['choices'],'snapshot')
    docs=['panel.json','protocol.md']
    if tag.startswith('test'):
        seal=jsonread(D/'seal.json')
        for k,v in seal['inputs'].items():check(ROOT/k,v)
        docs+=['formula.md','seal.json','pred.npz']
    p.update(phase=4595,parent=PRE93,seed=4561)
    p['design']=dict(docs={k:sha(D/k) for k in docs},offline=True,precision='FP32',arms=names95,q= q95,m=m95)
    for u in ['p4593_base','p4593_gpu','p4595_panel','p4595_gpu']:
        p['code'][u+'.py']=sha(Path(__file__).with_name(u+'.py'))
    p['environment'].update(remainingMiB=4096)
    b.gpu.__globals__['D']=D;b.gpu(p,execute)
if __name__=='__main__':start95(sys.argv[-1])
