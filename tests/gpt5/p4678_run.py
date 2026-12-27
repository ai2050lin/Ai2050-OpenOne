"""P4678. Single-prompt forecasts committed at hs14; native factorial replay."""
from p4678_panel import *
from p4667_run import runner,s,t,ar,gpu,cpu,Cache
from p4668_run import last_score
import torch.nn.functional as F
import psutil


def array(x):
    return cpu(x.contiguous())


def predict(x,dev,d):
    z=gpu(np.load(dev/'scores.npy')[:768])
    plus=gpu(np.load(dev/'arms.npz')['111'])
    h=gpu(np.load(dev/'last.npy',mmap_mode='r')[28,:768].copy())
    delta=h[ar(len(h))^1]-h
    targets=t.cat([((delta@d)/d.square().sum())[:,None],plus-z,z,z[ar(len(h))^1]-z,delta],1)
    result={}
    for k,b in x.items():
        a=gpu(np.load(dev/f'x{k}.npy'))
        u=t.cat([a,b])
        u=F.normalize(F.normalize(u,dim=-1)-F.normalize(a,dim=-1).mean(0),dim=-1)
        pieces=u.transpose(0,1)@u[:len(a)].permute(1,2,0)
        for key,sub in [('bag',pieces[:2]),('joint',pieces)]:
            m=sub.mean(0)
            g=(m+m.square())/2
            c=targets.mean(0)
            fit=t.linalg.solve(g[:len(a)]+.1*t.eye(len(a),device='cuda'),targets-c)
            result[key+str(k)]=array(c+g[len(a):]@fit)
    path=s.out/'pred.npz'
    np.savez(path,**result)
    write(s.out/'forecast.json',dict(time=time.strftime('%F %T'),hs=14,digest=sha(path),
          columns=['coefficient','positive d response x11','natural x11','other-natural x11','hs28 difference']))
    return gpu(result['joint14'][:,0]).clamp(-2,2)


def feed(block,x):
    m=block.mlp
    h=block.post_attention_layernorm(x)
    if hasattr(m,'gate_up_proj'):
        g,u=m.gate_up_proj(h).chunk(2,-1)
        return m.activation_fn(g),u
    return m.act_fn(m.gate_proj(h)),m.up_proj(h)


def down(block,z):
    v=block.mlp.down_proj(z)
    if hasattr(block,'post_mlp_layernorm'):
        v=block.post_mlp_layernorm(v)
    return v


class Run:
    def __init__(self):
        self.test=sys.argv[2] in ('q','g')
        tag=s.tag
        s.init_scores()
        self.rows=read(B/f"{tag}_{'test' if self.test else 'train'}.json")
        self.n=n=1280 if self.test else 768
        self.x,self.last=runner.inputs([r['ids'] for r in self.rows])
        self.all=ar(len(self.x))
        self.j=j=ar(n)
        self.alt=j^1
        self.p=p=self.last[:n]
        self.end=gpu([r['end'] for r in self.rows[:n]])
        self.start=self.rows[0]['start']
        self.rot=tuple(v[0,p][:,None] for v in s.rot)
        self.mask=ar(s.W)[None,:]<=p[:,None]
        self.d=gpu(np.load(U/(tag[0]+'t')/'operations.npz')['direct'])
        self.groups=read(U/(tag[0]+'t')/'groups.json')['direct']
        self.dev=runner.verify(tag[0]+'t') if self.test else None
        self.store=np.lib.format.open_memmap(s.out/'last.npy',mode='w+',dtype='float32',shape=(41,len(self.rows),s.H))
        self.mid=[]
        self.features={}
        self.site={}
        self.arms={}
        self.peak=0

    def trace(self,k):
        h=self.x[self.all,self.last]
        self.store[k]=array(h)
        if k in depths:
            end,p=self.end,self.p
            loc=ar(s.W)[None]
            def pool(mask):
                return t.bmm(F.normalize(mask.float(),p=1,dim=1)[:,None],self.x[:self.n])[:,0]
            features=t.stack([pool((loc>=self.start)&(loc<end[:,None])),pool((loc>end[:,None])&(loc<=p[:,None])),
                    self.x[self.j,end+5],self.x[self.j,p-3],h[:self.n]],1)
            np.save(s.out/f'x{k}.npy',array(features))
            if self.test:
                self.features[k]=features
                if k==14:
                    self.alpha=predict(self.features,self.dev,self.d)
                    self.features={}
                    s.log('predictions sealed',34)
        return h[:self.n]

    def natural(self,block,k):
        states=[]
        mems=[]
        for start in range(0,len(self.rows),40):
            x=self.x[start:start+40]
            pos=self.last[start:start+len(x)]
            mem=Cache()
            hook=block.post_attention_layernorm.register_forward_pre_hook(
                lambda _,args:states.append(args[0][ar(len(x)),pos]))
            try:
                x.copy_(block(x,position_embeddings=s.rot,past_key_values=mem if k>=24 else None,use_cache=False))
            finally:
                hook.remove()
            if k>=24:
                mems.append(mem.full)
        mid=t.cat(states)[:self.n]
        self.mid.append(array(mid@self.d/self.d.square().sum()))
        self.kv=tuple(t.cat(v) for v in zip(*mems))
        return mid

    def advance(self,block,h,want_mid=False):
        result=[]
        for j in self.j.split(256):
            mem=Cache(self.kv,j,self.p[j])
            stored=[]
            hook=block.post_attention_layernorm.register_forward_pre_hook(lambda _,args:stored.append(args[0])) if want_mid else None
            try:
                y=block(h[j,None],position_embeddings=tuple(v[j] for v in self.rot),
                        attention_mask=self.mask[j,None,None],past_key_values=mem,use_cache=False)
            finally:
                if hook:hook.remove()
            result.append((stored[0] if want_mid else y)[:,0])
        return t.cat(result)

    def project(self,h):
        return ((h@self.d)/self.d.square().sum())[:,None]*self.d

    def prepare(self,h):
        arms=self.arms
        noise=lambda v:F.normalize(t.randn_like(h))*v.norm(dim=1,keepdim=True)
        loss=h-self.cut
        a=self.project(loss)
        self.site['missing']=array(a@self.d/self.d.square().sum())
        arms.update(cut=self.cut,partial=self.cut+a,sham=self.cut+noise(a),restored=self.cut+loss)
        u=self.project(h-h[self.alt])/2
        arms.update(drop=h-u,drop_random=h-noise(u),undo=h-u+u,replay=h)
        sign=(1-2*(self.j%2))[:,None]
        arms.update(oracle=h+sign*self.d,opposite=h-sign*self.d,noise=h+noise(self.d.expand_as(h)),minus=h-self.d)
        if self.test:
            arms['predict']=h+self.alpha[:,None]*self.d

    def factorial(self,block,h,mid,after):
        arms=self.arms
        g0,u0=feed(block,mid)
        z=g0*u0
        base=down(block,z)
        self.site['native_error']=array((mid+base-after).abs().amax(1))
        for key in ('common','random'):
            ix=gpu(self.groups[key])
            diff=(z[:,ix]-z[self.alt][:,ix])/2
            self.site[key+'_gate']=array(g0[:,ix])
            self.site[key+'_up']=array(u0[:,ix])
            old=diff@block.mlp.down_proj.weight[:,ix].T
            arms[key+'_old']=after-old
            for scale,label in [(1,key),(.5,key+'_half'),(0,key+'_restore')]:
                v=z.clone()
                v[:,ix]-=diff
                v[:,ix]+=(1-scale)*diff
                arms[label]=mid+down(block,v)
        shifted=h+self.d
        for a in (0,1):
            b=self.advance(block,shifted,True) if a else mid+self.d
            g,u=feed(block,b)
            for i in (0,1):
                for j in (0,1):
                    arms[f'{a}{i}{j}']=b+down(block,(g if i else g0)*(u if j else u0))
            ix=gpu(self.groups['common'])
            self.site['gate'+str(a)]=array(g[:,ix])
            self.site['up'+str(a)]=array(u[:,ix])
        arms['plus_check']=self.advance(block,shifted)

    def execute(self):
        h=self.trace(0)
        s.log('ready',1)
        for k in range(40):
            with s.layers(k) as (block,):
                mid=self.natural(block,k)
                after=self.trace(k+1)
                if 24<=k<28:
                    x=h if k==24 else self.cut
                    v=self.advance(block,x,True)-x
                    b=x+(v+v[self.alt])/2
                    g,u=feed(block,b)
                    self.cut=b+down(block,g*u)
                    del g,u
                if k==28:
                    self.prepare(h)
                for key,x in self.arms.items():
                    self.arms[key]=self.advance(block,x)
                if k==28:
                    self.factorial(block,h,mid,after)
                h=after
                self.kv=None
                self.peak=max(self.peak,psutil.Process().memory_info().peak_wset)
            s.log('B'+str(k),2+int(94*(k+1)/40))
        self.store.flush()
        z=array(s.score(self.x,self.last))
        out={k:array(last_score(v)) for k,v in self.arms.items()}
        err={k:float(abs(out[k]-z[:self.n]).max()) for k in ['replay','restored','undo','common_restore','random_restore']}
        err['111']=float(abs(out['111']-out['plus_check']).max())
        err['native']=float(self.site['native_error'].max())
        err['oracle']=float(abs(out['oracle'][::2]-out['111'][::2]).max())
        print(err,flush=True)
        write(s.out/'audit.json',dict(err=err,n=self.n,count=len(out)*self.n,peak_host=self.peak,cols=s.cols,
             heads=s.net.config.num_attention_heads,kv=s.net.config.num_key_value_heads,H=s.H,units=s.net.config.intermediate_size))
        assert max(err.values())<.005 and np.isfinite(z).all() and all(np.isfinite(x).all() for x in out.values())
        np.save(s.out/'scores.npy',z)
        np.savez(s.out/'arms.npz',**out)
        np.savez(s.out/'site.npz',mid=self.mid,**self.site)


@t.no_grad()
def execute():
    Run().execute()


if __name__=="__main__":
    runner.B=B
    old.verify(B/'seal.json')
    runner.start(execute)
