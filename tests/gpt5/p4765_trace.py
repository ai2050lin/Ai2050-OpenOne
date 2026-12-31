"""Linear attribution of Qwen residual stream to true Up preactivations. No fitted features."""
from p4762_run import s,t,ar,cpu,gpu
import numpy as np
class Projection:
    def __init__(self,doc,p):
        self.p=p;self.doc=doc;self.items={}
        with s.layers(34)as(b,):
            self.w=b.mlp.up_proj.weight[doc['target']['34']].clone()*b.post_attention_layernorm.weight
            self.eps=b.post_attention_layernorm.variance_epsilon
    def apply(self,x):return x@self.w.T
    def record(self,j,b,x,bank):
        ptr=[0];p=self.p
        def att(m,inp,out):
            n=len(out);i=ptr[0];pos=p[i:i+n];r=ar(n)
            for name,v in [('attention',out[r,pos]),('before',inp[0][r,pos])]:
                if name=='before':
                    if str(j)not in self.doc['selected']:continue
                    hd=b.self_attn.head_dim
                    for key in ['selected','control']:
                        head=self.doc[key][str(j)];sl=slice(hd*head,hd*(head+1))
                        bank.setdefault(key,[]).append(v[:,sl]@(self.w@m.weight[:,sl]).T)
                else:bank.setdefault(name,[]).append(self.apply(v))
        def mid(m,inp):
            n=len(inp[0]);pos=p[ptr[0]:ptr[0]+n]
            if j==34:
                z=inp[0][ar(n),pos]
                bank.setdefault('scale',[]).append(t.rsqrt(z.square().mean(-1,keepdim=True)+self.eps))
        def mlp(m,inp,out):
            n=len(out);i=ptr[0];pos=p[i:i+n];ptr[0]+=n
            if j<34:bank.setdefault('mlp',[]).append(self.apply(out[ar(n),pos]))
        if j==29:self.items['entry']=self.apply(x[ar(len(x)),p])
        return [b.self_attn.o_proj.register_forward_hook(att),b.post_attention_layernorm.register_forward_pre_hook(mid),b.mlp.register_forward_hook(mlp)]
    def finish(self,j,bank):
        for k,v in bank.items():self.items[f'B{j}_{k}']=t.cat(v)
        if j==34:
            out={k:cpu(x)for k,x in self.items.items()}
            np.savez(s.out/'sources.npz',**out)
