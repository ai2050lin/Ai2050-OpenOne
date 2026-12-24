from p4590_base import *
import torch as t
import torch.nn.functional as F
TAPS=[8,12,19]
class Trial:
    def __init__(self,p,d):
        _,old,self.log=b.entry(d)
        panel=jsonread(D/'panel.json');self.rows=rr=panel['rows']
        n=len(rr);W=max(len(r['ids'])for r in rr);self.W=W
        ten=lambda x:t.tensor(x,device='cuda')
        ids=ten([r['ids']+[0]*(W-len(r['ids'])) for r in rr])
        self.lo=ten([r['start']for r in rr]);self.end=ten([r['end']for r in rr])
        self.pos=t.arange(W,device='cuda')[None]
        self.name=(self.pos>=self.lo[:,None])&(self.pos<self.end[:,None])
        self.at=self.end[:,None]+t.arange(7,device='cuda')
        self.I=t.arange(n,device='cuda')
        self.net=net=old.Stream(p['snapshot']);net.net.requires_grad_(False)
        t.set_float32_matmul_precision('highest')
        net.net.model.norm.float();self.hues=p['choices']
        self.colors=net.net.lm_head.weight[ten(sum(self.hues,[]))].float().contiguous()
        net.net.lm_head.to_empty(device='meta')
        self.x=net.net.model.embed_tokens(ids).float().contiguous()
        net.net.model.embed_tokens.to_empty(device='meta')
        self.angle=net.rope(self.x[:1],self.pos)
    def logits(self,h):
        return F.linear(self.net.net.model.norm(h),self.colors)
    def scores(self,h):
        z=self.logits(h)
        return t.stack([x.logsumexp(-1) for x in z.split(list(map(len,self.hues)),dim=-1)],-1)
    def parts(self,L,h):
        a=L.self_attn;u=L.input_layernorm(h);W=self.W
        q=a.q_norm(a.q_proj(u).view(len(h),W,40,128))
        k=a.k_norm(a.k_proj(u).view(len(h),W,8,128))
        v=a.v_proj(u).view(len(h),W,8,128)
        return q.transpose(1,2),k.transpose(1,2),v.transpose(1,2)
    def rotate(self,q,k):
        q,k=self.net.rotate(q,k,*self.angle)
        return q,k.repeat_interleave(5,1)
    def lens(self,h,idx):return h[t.arange(len(idx),device='cuda'),self.end[idx]+6]
def cat(v):return t.cat(v,0)
def cpu(x):return x.cpu().numpy()
@t.inference_mode()
def run(p,d):
    r=Trial(p,d);x=r.x;I=r.I;e=r.end;n=len(I);W=r.W
    loc=(r.lo[:,None]+t.arange(11,device='cuda')).clamp_max(W-1)
    valid=loc<e[:,None]
    states={'full':x}
    scales={'full':0.,'plus':.05,'minus':-.05}
    saveLens={};errors=[]
    for l in range(40):
        if l==8:states.update(plus=x.clone(),minus=x.clone())
        vs=[];attns=[];blocks=[]
        with r.net.block(l)as L:
            L.float().requires_grad_(False);O=L.self_attn.o_proj
            for lo in range(0,n,32):
                idx=I[lo:lo+32];ni=len(idx);ii=I[:ni]
                cache={}
                for key,h in states.items():
                    u=h[idx];q,k,v=r.parts(L,u)
                    q,k=r.rotate(q,k)
                    if key=='full' and l in TAPS:
                        qq=q.transpose(1,2)[ii[:,None],r.at[idx]].transpose(1,2)
                        raw=(qq@k.transpose(2,3))*L.self_attn.scaling
                        a=raw.masked_fill(r.pos[:,None,None,:]>r.at[idx,None,:,None],-t.inf).softmax(-1)
                        attns.append(cpu(a.gather(3,loc[idx,None,None,:].expand(-1,40,7,-1))*valid[idx,None,None,:]))
                        vs.append(cpu(v.transpose(1,2)[ii[:,None],loc[idx]]*valid[idx,:,None,None]))
                    def sd(w):return F.scaled_dot_product_attention(q,k,w.repeat_interleave(5,1),is_causal=True)
                    z=sd(v)
                    if key!='full' and l<20:
                        z=t.where((r.pos>=e[idx,None])[:,None,:,None],sd(v*(1+scales[key]*r.name[idx,None,:,None])),z)
                    att=O(z.transpose(1,2).reshape_as(u))
                    post=u+att;mlp=L.mlp(L.post_attention_layernorm(post))
                    h[idx]=post+mlp
                    if key!='full':
                        qq=q.transpose(1,2)[ii,e[idx]+6]
                        raw=(qq[:,:,None,:]@k.transpose(2,3)).squeeze(2)*L.self_attn.scaling
                        a=raw.masked_fill(r.pos[:,None,:]>e[idx,None,None]+6,-t.inf).softmax(-1)
                        cache[key]=(a,v,r.lens(att,idx),r.lens(mlp,idx))
                if l>=8:
                    ap,vp,op,mp=cache['plus'];am,vm,om,mm=cache['minus']
                    # Last query output. Exact midpoint identity for A times V. The name states are unmodified.
                    mask=r.name[idx,None,:,None]
                    base=(vp+vm)*.5
                    a0=(ap+am)*.5
                    def write(a,v):
                        return O((a[:,:,None,:]@v.repeat_interleave(5,1)).reshape(ni,5120))
                    direct=write(a0,base*mask) if l<20 else t.zeros_like(op)
                    diff=(vp-vm)*10
                    if l<20:base=base+(.025*(vp-vm)*mask)
                    route=write((ap-am)*10,base)
                    payload=write(a0,diff)
                    err=(op-om)*10-direct-route-payload
                    blocks.append(t.stack([direct,route,payload,(mp-mm)*10,err],1))
            if l>=8:
                vals=cat(blocks)
                errors.append(float(vals[:,4].abs().max()))
                np.save(d/f'path{l}.npy',cpu(vals))
        if l in TAPS:np.savez(d/f'B{l}.npz',v=np.concatenate(vs),a=np.concatenate(attns),valid=cpu(valid))
        if l>=8:
            saveLens['h'+str(l+1)]=cpu(t.stack([r.scores(r.lens(h,I))for h in states.values()],1))
        if l%2==1:r.log(f'B{l}',l+1,41)
    out={k:cpu(r.scores(r.lens(h,I)))for k,h in states.items()}
    np.savez(d/'scores.npz',**out)
    np.savez(d/'lens.npz',**saveLens)
    np.savez(d/'readout.npz',h=cpu(t.stack([r.lens(h,I) for h in states.values()],1)),colors=cpu(r.colors),norm=cpu(r.net.net.model.norm.weight),eps=r.net.net.model.norm.variance_epsilon,err=errors)
    r.net.load('lm_head');w=r.net.net.lm_head.weight.float()
    np.save(d/'vocab.npy',cpu(cat([F.linear(r.net.net.model.norm(z),w).argmax(-1) for z in r.lens(x,I).split(32)])))
    need(np.isfinite(errors).all()and all(np.isfinite(o).all()for o in out.values()),'values')
    print('max attn projection remainder',max(errors))
    r.log('done',41,41)
if __name__=='__main__':stage90(sys.argv[-1],run,dict(taps=TAPS,scale=.05))
