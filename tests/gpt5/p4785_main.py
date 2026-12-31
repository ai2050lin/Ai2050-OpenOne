"""Shared exact prefix, explicit suffix causal mask, full sequence reference."""
from p4785_panel import *
from p4776_main import lib,s,t,score,runtime,ar,cpu,last
from p4772_main import step,runner,apply_rotary_pos_emb
runtime.R=lib.R=R
NAT=576;CUT=150
class Join:
    def __init__(self,kv,ix):self.kv=kv;self.ix=ix
    def update(self,k,v,*args,**kwargs):
        self.full=tuple(t.cat((a[self.ix],u),2)for a,u in zip(self.kv,(k,v)))
        return self.full
class Batch:
    def __init__(self,doc,indices):
        rows=[doc['seq'][i]for i in indices];x,self.p=runner.inputs(rows)
        self.q=ar(len(rows));self.reg=t.tensor([doc['reg'][i]+[0]*(s.W-len(doc['seq'][i]))for i in indices],device='cuda')
        _,key,inv=np.unique(np.array([v[:CUT]for v in rows]),axis=0,return_index=True,return_inverse=True)
        self.inv=t.tensor(inv,device='cuda');self.h=x[key,:CUT].contiguous()
        self.x=x[:,CUT:].contiguous();self.rot=tuple(v[:,:CUT]for v in s.rot);self.tail=tuple(v[:,CUT:]for v in s.rot)
        self.mask=(ar(s.W)[None,:]<=ar(s.W)[CUT:,None])[None,None]
        self.bag=(x*(ar(s.W)[None,:]<=self.p[:,None])[:,:,None]).sum(1)/(self.p[:,None]+1)
        self.reference=x[:2].clone()
    def get(self):return self.x[self.q,self.p-CUT]
    def advance(self,b,kv=False,probe=False):
        prefix=step(b,self.h,self.rot,CUT)
        out=[[],[]];z=[];tracks=[]
        for q in self.q.split(64):
            cache=Join(prefix,self.inv[q]);hooks=[]
            if probe:
                def capture(mod,args):
                    z.append(args[0][ar(len(q)),self.p[q]-CUT][:,units].clone())
                hooks.append(b.mlp.down_proj.register_forward_pre_hook(capture))
            try:self.x[q]=b(self.x[q],position_embeddings=self.tail,past_key_values=cache,attention_mask=self.mask,use_cache=False)
            finally:
                for h in hooks:h.remove()
            if kv:
                for r,w in zip(out,cache.full):r.append(w)
        if probe:self.z=t.cat(z)
        if kv:return tuple(t.cat(a)for a in out)
def run(doc):
    for start in range(0,len(doc['seq']),NAT):
        check_write(R,3<<30)
        ix=np.arange(start,start+NAT);d=Batch(doc,ix);pack=dict(h0=cpu(d.bag))
        for l in range(32):
            with s.layers(l)as(b,):
                d.advance(b,probe=l==18);step(b,d.reference,s.rot)
                if l in [7,13,16]:pack['h'+str(l+1)]=cpu(d.get())
            if l%8==7:s.log(f'{start} B{l}',int(100*(start+NAT*(l+1)/33)/len(doc['seq'])))
        t.cuda.empty_cache();w=s.load('lm_head.weight');pack.update(score(d.get(),w));delw=score(d.reference[ar(2),d.p[:2]],w);del w
        pack.update(z=cpu(d.z),ref=delw['option'],refID=delw['ids'])
        e=abs(pack['option'][:2]-pack['ref']).max();assert e<.03,e
        assert all(np.isfinite(v).all()for v in pack.values())
        np.savez(M/f'part{start:04d}.npz',**pack)
        s.log(f'calibration {start+NAT} ref={e:.6f}',int(100*(start+NAT)/len(doc['seq'])))
        del d,pack;t.cuda.empty_cache()
if __name__=='__main__':runtime.run(run,'main')
