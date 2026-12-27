"""Per-position orthogonal rotation. Reuse P4684 propagation, no weight edits."""
from p4685_route import *
def length(x):
    return x.norm(dim=-1,keepdim=True)
class Dose(Map):
    def changes(self,embedding):
        original=self.x
        n=(original[self.donor]-original)*self.prefix[...,None]-embedding
        size=length(n)
        a=n/size.clamp_min(1e-20)
        u=t.randn_like(n)
        u-=a*(u*a).sum(-1,keepdim=True)
        u=u/length(u).clamp_min(1e-20)
        dot=(a*u).sum(-1).abs()
        self.errors['orth']=float(dot.max())
        assert self.errors['orth']<.001
        states=dict(base=original,E=original+embedding)
        info=dict(n=array(size[...,0]),E=array(length(embedding)[...,0]),dot=array(dot))
        scale=n.flatten(1).norm(dim=-1)
        assert scale.min()>0
        for angle in (0,60,90):
            c={0:1,60:.5,90:0}[angle]
            direction=c*n+(1-c*c)**.5*size*u
            for step in range(1,5):
                name=f'a{angle}_{step}'
                states[name]=states['E']+(step/4)*direction
                norm=length(states[name]-states['E'])
                err=float(((norm-size*(step/4)).abs().flatten(1).amax(1)/(scale*(step/4))).max())
                assert err<.001,(name,err)
                self.errors[name]=err
                info[name]=array(norm[...,0])
        check(self,'hs8',states['a0_4'][self.prefix],original[self.donor][self.prefix])
        np.savez(s.out/'norms.npz',**info)
        return states

    def measure(self,ix):
        s.log('inputs',1)
        embedding=self.x[self.donor]-self.x
        assert (embedding*~self.prefix[...,None]).abs().max()==0
        states={'base':self.x}
        for k in range(40):
            with s.layers(k) as (block,):
                if k==8:
                    states=self.changes(embedding)
                    del embedding
                if k==28:
                    h={name:x[self.j,self.p] for name,x in states.items()}
                for name,x in states.items():
                    mem=[]
                    for chunk in x.split(32):
                        cache=Cache()
                        chunk.copy_(block(chunk,position_embeddings=s.rot,past_key_values=cache if k>=28 else None,use_cache=False))
                        if k>=28:mem.append(cache.full)
                    if k<28:continue
                    kv=tuple(t.cat(z) for z in zip(*mem))
                    if name=='base':basekv=kv
                    self.kv=tuple(t.where(self.prefix[:,None,:,None],u,v) for u,v in zip(kv,basekv))
                    h[name]=self.advance(block,h[name])
                    if name=='base':check(self,'noop',h[name],x[self.j,self.p])
                    del mem
                self.peak=max(self.peak,psutil.Process().memory_info().peak_wset)
            s.log('B'+str(k),2+int(95*(k+1)/40))
        scores={key:array(last_score(u)) for key,u in h.items()}
        prior=runner.verify(s.tag[0])
        check(self,'base',scores['base'],np.load(prior/'arms.npz')['000'][ix])
        assert all(np.isfinite(x).all()for x in scores.values())
        np.savez(s.out/'arms.npz',**scores)
        write(s.out/'audit.json',dict(n=len(ix),indices=ix,errors=self.errors,peak_host=self.peak))

@t.no_grad()
def run():
    rows=read(B/f'{s.tag}_test.json')
    ix=[i for i,r in enumerate(rows) if not r['real'] and not r['vocab'] and not r['gap'] and r['query']!=1]
    assert len(ix)==256 and all(ix[i^2]==(j^2) for i,j in enumerate(ix))
    Dose([rows[i]for i in ix]).measure(ix)
if __name__=='__main__':
    runner.B=B
    old.verify(B/'seal.json')
    old.verify(B/'dose_lock.json')
    runner.start(run)
