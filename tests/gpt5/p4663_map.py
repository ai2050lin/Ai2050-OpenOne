"""B0–19 natural-state atlas and signed attribution in each model's native basis."""
from p4663_panel import B,src,read,write,Path,sha,ROOT
import p4612_base as runner
from p4609_stream import t,np
import p4609_stream as s
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb as qrot
from transformers.models.glm.modeling_glm import apply_rotary_pos_emb as grot

def gpu(x):
    return t.as_tensor(x,device='cuda')

def unit(x):
    return t.nn.functional.normalize(x,dim=-1)

class Panel:
    def __init__(self):
        design=read(B/'design.json')
        self.rows=read(B/(s.tag+'.json'))
        self.x,self.last=runner.inputs([r['ids'] for r in self.rows])
        self.span=s.span(self.rows)
        self.starts=gpu([r['start'] for r in self.rows])
        self.obj=gpu([r['index'] for r in design['items']])
        target=design['targets']
        self.tgt=self.obj[target]
        self.disc=self.obj[design['discovery']]
        self.wrong=self.obj[design['donors']]
        self.mate=self.obj[gpu(target)^1]
        self.contrast=t.zeros(len(target),331,device='cuda')
        for j,i in enumerate(target):
            alt=self.obj[design['controls'][str(i)]]
            self.contrast[j,alt]=-1/len(alt)
            self.contrast[j,self.mate[j]]=1
        self.frames=gpu([1,2,4,5])
        def index(obj):
            return (self.frames[:,None]*331+obj).flatten()
        self.rec=index(self.tgt)
        self.same=index(self.mate)
        self.other=index(self.wrong)
        for donor in [self.same,self.other]:
            assert t.equal(self.span[self.rec],self.span[donor])
            assert t.equal(self.last[self.rec],self.last[donor])
        self.storage={}
        self.old=src/(s.tag[0]+'2')
        self.errors={}

    def average(self,val):
        return val.view(6,331,-1)[:,self.disc].mean(1)[self.frames].repeat_interleave(len(self.tgt),0)

    def replay(self,k,val):
        truth=np.load(self.old/(k+'.npy'),mmap_mode='r')
        a=val.reshape(2,3,331,*val.shape[1:])[:,:2].transpose(1,2).reshape(truth.shape)
        error=float(np.max(np.abs(a.cpu().numpy()-truth)))
        self.errors[k]=error
        write(s.out/'replay.json',self.errors)
        assert error<.005,(k,error)

    def keep(self,key,val):
        self.storage.setdefault(key,[]).append(val.cpu().numpy())

    def save_state(self,h,j):
        if j in (0,4,8):
            tt=t.arange(len(h),device='cuda')
            v=h[tt[:,None],self.last[:,None]+gpu([-3,-2,-1,0])]
            self.replay('h'+str(j),t.cat([s.pool(h,self.span)[:,None],v],1))
        seq=h[self.span]
        assert t.isfinite(seq).all()
        self.keep('pieces',seq.to(t.float16))
        v=seq.float()
        self.keep('piece_peak',v.abs().max())
        self.geometry('state',t.stack([s.pool(h,self.span),h[t.arange(len(h)),self.last]],1))

    def geometry(self,key,x):
        # two positions, six frames, 331 candidates; exclude no candidates from centering
        x=x.transpose(0,1).reshape(2,6,331,-1)
        centered=x-x.mean(2,keepdim=True)
        a=unit(centered)
        for label,m in [('center',a),('raw',unit(x))]:
            d=(m[:,:,self.tgt]*(self.contrast@m)).sum(-1)
            self.keep(key+'_'+label,d)
        return centered,a

    def measure(self,layer,fields,k):
        att=layer.self_attn
        head_width=att.head_dim
        total=fields['att']+fields['mlp']
        for key,x in fields.items():
            self.geometry(key,x)
        centered,a=self.geometry('total',total)
        vec=(self.contrast@a)/centered[:,:,self.tgt].norm(dim=-1,keepdim=True).clamp_min(1e-10)
        parts=[]
        for key,proj in [('head',att.o_proj),('product',layer.mlp.down_proj)]:
            raw=fields[key].transpose(0,1).reshape(2,6,331,-1)
            z=(raw[:,:,self.tgt]-raw.mean(2,keepdim=True))*(vec@proj.weight)
            if key=='head':
                z=z.reshape(*z.shape[:-1],-1,head_width).sum(-1)
            self.keep(key+'_signed',z)
            parts.append(z.sum(-1))
        err=(sum(parts)-gpu(self.storage['total_center'][-1])).abs().max().item()
        self.keep('sum_error',gpu(err))
        assert err<.001,err
        if k==13:
            self.replay('write',fields['write2']) if 'write2' in fields else None
            self.reference=total[:,1].clone()
            self.candidates={}
            summary={}
            for key,proj,group,n in [('head',att.o_proj,head_width,4),('product',layer.mlp.down_proj,1,128)]:
                v=total[:,1].reshape(2,3,331,-1)[:,0,self.disc]
                v=v-v.mean(1,keepdim=True)
                direction=unit(v)[:,t.arange(len(self.disc))^1]/v.norm(dim=-1,keepdim=True).clamp_min(1e-10)
                raw=fields[key][:,1].reshape(2,3,331,-1)[:,0,self.disc]
                raw=raw-raw.mean(1,keepdim=True)
                def grouped(a):
                    return a.reshape(2,len(self.disc),-1,group).sum(-1).mean((0,1))
                score=grouped(raw*(direction@proj.weight))
                power=grouped(raw.square()*proj.weight.square().sum(0)).cpu().numpy()
                chosen=score.topk(n).indices.tolist()
                available=set(range(len(power)))-set(chosen)
                ref=[]
                for j in chosen:
                    c=min(available,key=lambda u:(abs(power[u]-power[j]),u))
                    available.remove(c)
                    ref.append(c)
                self.candidates[key]=[(gpu(ids)[:,None]*group+t.arange(group,device='cuda')).flatten() for ids in [chosen,ref]]
                summary[key]=dict(chosen=chosen,control=ref,score=score.tolist(),power=power.tolist())
            write(s.out/'chosen.json',summary)

def taps(layer,x,last,mask):
    m=layer.self_attn
    captured={}
    def hook(name):
        def cache(mod,args,v):
            captured[name]=v
        return cache
    def pre(mod,args):
        captured['head']=args[0]
    hooks=[m.o_proj.register_forward_pre_hook(pre)]
    projections=([('gu',layer.mlp.gate_up_proj)] if s.tag=='glm' else
                 [('gate',layer.mlp.gate_proj),('up',layer.mlp.up_proj)])
    for name,mod in [('q',m.q_proj),('k',m.k_proj),('v',m.v_proj),('att',m.o_proj),
                     *projections,('mlp',layer.mlp.down_proj)]:
        hooks.append(mod.register_forward_hook(hook(name)))
    try:
        y=s.block(layer,x)
    finally:
        for h in hooks:h.remove()
    q,k,v=[captured.pop(name) for name in ('q','k','v')]
    def split(z):return z.reshape(len(x),s.W,-1,m.head_dim)
    u,w=split(q),split(k)
    if s.tag=='qwen':
        u,w=m.q_norm(u),m.k_norm(w)
    qh,kh=(qrot if s.tag=='qwen' else grot)(u.transpose(1,2),w.transpose(1,2),*s.rot)
    copies=qh.size(1)//kh.size(1)
    pos=t.arange(s.W,device='cuda')
    logits=(qh@kh.repeat_interleave(copies,1).mT)*m.scaling
    prob=logits.masked_fill(pos[None,:]>pos[:,None],-t.inf).softmax(-1)
    rebuilt=(prob@split(v).transpose(1,2).repeat_interleave(copies,1)).transpose(1,2).reshape_as(captured['head'])
    rel=(rebuilt-captured['head']).norm()/captured['head'].norm().clamp_min(1e-10)
    prefix=pos[None,:]<mask.int().argmax(1)[:,None]
    roles=t.stack([prefix,mask,~(prefix|mask)],-1).float()
    captured['qk']=(prob@roles[:,None]).transpose(1,2).flatten(2)
    if s.tag=='glm':
        gate,captured['up']=captured.pop('gu').chunk(2,-1)
        captured['gate']=layer.mlp.activation_fn(gate)
    else:
        captured['gate']=layer.mlp.act_fn(captured['gate'])
    captured['product']=captured['gate']*captured['up']
    row=t.arange(len(x),device='cuda')
    summary={k:t.stack([s.pool(z,mask),z[row,last]],1) for k,z in captured.items()}
    ends=last[:,None]+gpu([-1,0])
    return y,summary,(y-x)[row[:,None],ends],k,v,rel

def capture(panel,layer,k):
    fields={}
    ks,vs,checks,write2=[],[],[],[]
    for start in range(0,len(panel.x),48):
        sl=slice(start,start+48)
        y,d,w,keys,values,err=taps(layer,panel.x[sl],panel.last[sl],panel.span[sl])
        panel.x[sl].copy_(y)
        for label,value in d.items():fields.setdefault(label,[]).append(value)
        ks.append(keys)
        vs.append(values)
        checks.append(err)
        write2.append(w)
    error=t.stack(checks).max()
    assert error<.001,error
    panel.keep('attention_error',error)
    fields={key:t.cat(z) for key,z in fields.items()}
    panel.keep('mass',fields['qk'].view(6,331,2,-1,3)[:,panel.obj])
    panel.measure(layer,fields,k)
    if k==13:
        panel.replay('write',t.cat(write2))
    return fields,t.cat(ks),t.cat(vs)
