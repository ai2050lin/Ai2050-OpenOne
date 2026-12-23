"""Original Qwen conditional V-edge attenuation and restoration, paired on both templates."""
from p4588_material import *
from p4582_dev import initial82
import torch as t
from torch.nn import functional as F
conditions=['full','noG','noS','neither','halfG','halfS','halfBoth','cut','restoreS','restoreQ','both']
def launch(tag):
    check88()
    p=initial82(tag)
    need(ix['snapshot']==p['snapshot'] and ix['choices']==p['choices'] and p['design']['bank']==bank,'P4577 mismatch')
    for name in ['selection.json','protocol.md']:need((D/name).exists(),name)
    p.update(phase=4588,parent=sha(HOME/'final.json'))
    p['design']=dict(protocol=sha(D/'protocol.md'),selection=sha(D/'selection.json'),bank=sha(D77.parent/'offline_plan.json'),arms=conditions,offline=True,scope='Frozen FP32 Qwen3-14B, V masking, activations only. One GPU under one hour.')
    for f in Path(__file__).parent.glob('p4588_*.py'):p['code'][f.name]=sha(f)
    b.gpu.__globals__['D']=D
    b.gpu(p,compute)
@t.inference_mode()
def compute(p,d):
    _,old,log=b.entry(d);sel=jsonread(D/'selection.json')
    rows=[];idx=[]
    for i in sel['used']:
        for j in range(2):
            for f in range(2):
                r=bank['sets'][f][i*4+2*j];a,e=r['pos'][4],r['pos'][6]
                need(r['ids'][a:e]==plants[i]['token'][j],'alignment')
                rows.append([r['ids'],a,a+sel['split'][str(i)][j],e])
                idx.append((i,j,f))
    W=max(len(r[0]) for r in rows)
    ids=t.tensor([r[0]+[0]*(W-len(r[0]))for r in rows],device='cuda')
    a,bound,e=t.tensor([r[1:]for r in rows],device='cuda').T[:,:,None]
    pos=t.arange(W,device='cuda')[None]
    G=(pos>=a)&(pos<bound);S=(pos>=bound)&(pos<e);Q=pos>=e
    net=old.Stream(p['snapshot'])
    net.net.requires_grad_(False)
    t.set_float32_matmul_precision('highest')
    net.net.model.norm.float();hues=p['choices']
    colors=net.net.lm_head.weight[t.tensor(sum(hues,[]),device='cuda')].float().contiguous()
    net.net.lm_head.to_empty(device='meta')
    x=net.net.model.embed_tokens(ids).float().contiguous()
    net.net.model.embed_tokens.to_empty(device='meta')
    angle=net.rope(x[:1],pos)
    n=len(rows);I=t.arange(n,device='cuda')
    states={'full':x,'cut':x.clone()}
    zero=0.
    doses={'noG':(1,0),'noS':(0,1),'neither':(1,1),'halfG':(.5,0),'halfS':(0,.5),'halfBoth':(.5,.5)}
    def apply(L,h,j,key,sl):
        att=L.self_attn
        v0=L.input_layernorm(h)
        q=att.q_norm(att.q_proj(v0).view(len(h),W,40,128))
        k=att.k_norm(att.k_proj(v0).view(len(h),W,8,128))
        q,k=net.rotate(q.transpose(1,2),k.transpose(1,2),*angle)
        k=k.repeat_interleave(5,1)
        v=att.v_proj(v0).view(len(h),W,8,128).transpose(1,2).repeat_interleave(5,1)
        def sd(v):return F.scaled_dot_product_attention(q,k,v,is_causal=True)
        z=sd(v)
        if j<8 and key=='cut':
            z=t.where(S[sl,None,:,None],sd(v*(~G[sl,None,:,None])),z)
        if 8<=j<20 and key in doses:
            dg,ds=doses[key]
            w=1.-G[sl].float()*dg-S[sl].float()*ds
            z=t.where(Q[sl,None,:,None],sd(v*w[:,None,:,None]),z)
        x1=h+att.o_proj(z.transpose(1,2).reshape_as(h))
        return x1+L.mlp(L.post_attention_layernorm(x1))
    for j in range(40):
        if j==8:
            h,z=states['full'],states['cut']
            zero=float(t.max(t.where((S|Q)[...,None],0.,(h-z).abs())))
            need(zero==0,'prefix leak')
            states.update({name:h.clone()for name in doses})
            for k,mask in [('restoreS',S),('restoreQ',Q),('both',S|Q)]:states[k]=t.where(mask[...,None],h,z)
            need(t.equal(h,states['both']),'recombine')
            del h,z
        with net.block(j) as L:
            L.float().requires_grad_(False)
            for key,h in states.items():
                for lo in range(0,n,32):
                    sl=slice(lo,lo+32)
                    h[sl]=apply(L,h[sl],j,key,sl)
        if j==19:
            for k in doses:need(t.equal(states[k][~Q],states['full'][~Q]),'name changed')
        if j%2==1:log('B'+str(j),j+1,41)
    def score(h):
        a=F.linear(net.net.model.norm(h[I,e[:,0]+6]),colors)
        return t.stack([x.logsumexp(-1)for x in a.split(list(map(len,hues)),dim=1)],1)
    v=t.stack([score(states[k])for k in conditions],1).cpu().numpy()
    drift=abs(v[:,0]-v[:,-1]).max()
    need(drift<.0002 and np.isfinite(v).all(),'restoration')
    ref=[]
    for f in range(2):
        fn=D77/f'score_{f}.npy';check(fn,jsonread(D77/'index.json')['files'][fn.name])
        ref.append(np.load(fn).reshape(580,4,2,18,11))
    y=np.array([ref[f][i,j*2,1,0] for i,j,f in idx])
    agree=(v[:,0].argmax(-1)==y.argmax(-1)).mean()
    print('calibration',agree,drift,zero)
    np.savez(d/'scores.npz',y=v,idx=idx,bf=y,arms=conditions)
    need(agree>=.95,'baseline')
    log('done',41,41)
if __name__=='__main__':launch(sys.argv[-1])
