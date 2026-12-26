"""Fixed B12 upstream intervention and paired terminal MLP clamps."""
from p4667_base import *
import p4612_base as runner
import p4609_stream as s
from p4609_stream import t
import sys
def ar(n):return t.arange(n,device='cuda')
def gpu(v):return t.as_tensor(v,device='cuda')
def cpu(v):return v.cpu().numpy()
class Cache:
    def __init__(self,mem=None,j=None,pos=None):
        self.mem=mem;self.j=j;self.pos=pos
    def update(self,k,v,*args,**kwargs):
        if self.mem is None:
            self.full=(k,v)
            return k,v
        out=[]
        for x,y in zip(self.mem,(k,v)):
            z=x[self.j]
            z[ar(len(k)),:,self.pos,:]=y[:,:,0]
            out.append(z)
        return tuple(out)
def forward(l,x,last,collect):
    mem=[];z=[]
    for a in range(0,len(x),40):
        q=x[a:a+40];p=last[a:a+40];c=Cache()
        hook=l.mlp.down_proj.register_forward_pre_hook(lambda mod,args:z.append(args[0][ar(len(q)),p]))
        try:
            q.copy_(l(q,position_embeddings=s.rot,past_key_values=c if collect else None,use_cache=False))
        finally:hook.remove()
        if collect:mem.append(c.full)
    return t.cat(z),mem
def replay(l,arms,sources,last,mem):
    kv=[t.cat(m)for m in zip(*mem)]
    n=len(last)
    src=gpu(sources)
    for a,q in enumerate(arms.view(-1,s.H).split(384)):
        r=ar(len(q))+a*384;i=r%n;p=last[i]
        c=Cache(kv,src[r//n]*n+i,p)
        mask=ar(s.W)[None,:]<=p[:,None]
        rot=tuple(v[0,p][:,None]for v in s.rot)
        q.copy_(l(q[:,None],position_embeddings=rot,past_key_values=c,attention_mask=mask[:,None,None],use_cache=False)[:,0])
def select(z,diff,label,col):
    e=t.stack([diff[label==j].abs().mean(0)for j in range(5)])*col
    ids=[];used=t.zeros_like(col,dtype=t.bool)
    for j in range(7):
        if j<5:
            group=[i for i in range(5)if (i<2)==(j<2)and i!=j]
            val=e[j]-e[group].mean(0)
        elif j==5:val=e.mean(0)
        else:val=z.abs().mean(0)*col
        idx=val.masked_fill(used,-t.inf).topk(64).indices
        used[idx]=True;ids.append(idx)
    return t.stack(ids)
def sparse(d,col):
    a=(d*col).square()
    energy=a.sum(1)
    return t.stack([energy.sqrt(),energy.square()/a.square().sum(1).clamp_min(1e-25),a.topk(64).values.sum(1)/energy.clamp_min(1e-25)],1)
@t.no_grad()
def run():
    dev=s.out.name.endswith('d')
    doc=read(B/(s.tag+'.json'))
    s.cols+=doc['order']
    assert len(s.cols)==13 and all(len(z)==1 for z in s.cols[-2:])
    rows=[r for r in doc['rows']if r['dev']==dev]
    label=gpu([r['role']for r in rows]);pos=gpu([r['pos']for r in rows])
    n=len(rows);ix=ar(n)
    if not dev:
        ref=runner.verify(s.tag[0]+'d')
        assert read(ref/'plan.json')['seal']==sha(B/'seal.json')
        write(s.out/'discovery.json',dict(source=sha(ref/'done.json')))
        frozen=np.load(ref/'freeze.npz')
    s.init_scores()
    x,last=runner.inputs([r['ids']for r in rows])
    s.log('inputs'+str(n),1)
    for k in range(12):
        s.fwd(x,k,40);s.log('B'+str(k),2+k)
    first={}
    refrow=gpu([first.setdefault(r['i'],j) if r['frame']!='pre' else j for j,r in enumerate(rows)])
    u=[];freeze={};audit={}
    with s.layers(12)as (l,):
        for a in range(0,n,40):
            h=x[a:a+40];y,z=s.tapped(l,h)
            u.append(z[ar(len(h)),pos[a:a+40]])
            h.copy_(y)
        del y,z,h
        z=t.cat(u);del u
        w=l.mlp.down_proj.weight
        if dev:
            idx=(z[refrow.unique()].std(0)*w.norm(dim=0)).topk(256).indices
            mean=z[refrow.unique()][:,idx].mean(0)
            freeze.update(idx=cpu(idx),mean=cpu(mean))
        else:idx,mean=gpu(frozen['idx']),gpu(frozen['mean'])
        d=(z[:,idx]-mean)@w[:,idx].T
        audit['fixed']=float((d-d[refrow]).abs().max())
        audit['natural']=float((x[ix,pos]-x[refrow,pos]).abs().max())
        assert max(audit.values())<.005,audit
        d=d[refrow]
        bad=x.clone();bad[ix,pos]-=d
        np.savez(s.out/'up.npz',write=cpu(d),source=cpu(refrow),idx=cpu(idx),z=cpu(z[:,idx]))
        del z,w,d
    names=[];sources=[];arms=None;trace=[];norms=[]
    for k in range(13,40):
        with s.layers(k)as (l,):
            z,cm=forward(l,x,last,arms is not None)
            b,bm=forward(l,bad,last,arms is not None)
            if arms is not None:replay(l,arms,sources,last,cm+bm)
            del cm,bm
            w=l.mlp.down_proj.weight
            col=w.norm(dim=0)
            diff=z-b
            trace.append(cpu(sparse(diff,col)))
            if k in (20,28,34):
                key='D'+str(k)
                ids=select(z,diff,label,col) if dev else gpu(frozen[key])
                assert ids.unique().numel()==448
                if dev:freeze[key]=cpu(ids)
                np.savez(s.out/(key+'.npz'),ids=cpu(ids),dz=cpu(diff),z=cpu(z[:,ids.flatten()]),col=cpu(col))
                edits=t.stack([diff[:,g]@w[:,g].T for g in ids])
                mag=edits.norm(dim=-1,keepdim=True)
                norms.append(cpu(mag[:,:,0]))
                minimum=mag.min(0).values
                new=[]
                def arm(title,base,change):
                    new.append((bad if base else x)[ix,last]+change)
                    names.append(key+title);sources.append(base)
                if k==20:
                    arm('clean',0,0);arm('bad',1,0)
                for j in range(7):
                    arm('save'+str(j),1,edits[j])
                    arm('cut'+str(j),0,-edits[j])
                    arm('unit'+str(j),1,edits[j]*(minimum/mag[j].clamp_min(1e-20)))
                for j in range(3):
                    u=t.randn_like(edits[0])
                    arm('rand'+str(j),1,t.nn.functional.normalize(u)*minimum)
                arms=t.cat(([arms] if arms is not None else [])+[t.stack(new)])
                del new,edits,u
            del z,b,w,col,diff
        t.cuda.synchronize()
        if k in (20,28,34):t.cuda.empty_cache()
        s.log('B'+str(k),14+int((k-13)*3.1))
    clean=s.score(x,last);broken=s.score(bad,last)
    resp=t.stack([s.score(h[:,None],t.zeros_like(last))for h in arms])
    audit.update(clean=float((resp[0]-clean).abs().max()),bad=float((resp[1]-broken).abs().max()))
    write(s.out/'audit.json',audit)
    assert max(audit.values())<.005 and t.isfinite(resp).all(),audit
    np.savez(s.out/'effects.npz',clean=cpu(clean),bad=cpu(broken),values=cpu(resp),names=names,trace=trace,norms=norms)
    if dev:
        responses=t.cat([(clean-broken)[None],resp-t.stack([broken if j else clean for j in sources])])
        freeze['means']=cpu(t.stack([responses[:,label==j].mean(1)for j in range(5)]))
        np.savez(s.out/'freeze.npz',**freeze)
    del arms
    head=s.load('lm_head.weight')
    kl=[]
    for i in range(0,n,48):
        q=ix[i:i+48]
        a,b=[(s.net.model.norm(h[q,last[q]])@head.T).log_softmax(-1)for h in [x,bad]]
        kl.append(cpu(t.stack([(a.exp()*(a-b)).sum(-1),a.argmax(-1),b.argmax(-1)],1)))
    np.save(s.out/'vocab.npy',np.concatenate(kl))
if __name__=='__main__':
    runner.B=B
    for k,h in read(B/'seal.json').items():assert sha(ROOT/k)==h,k
    runner.start(run)
