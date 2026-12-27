"""Entry test. Prefix only, global and token-wise matching, then full residual propagation."""
from p4684_route import Route,check,runner,s,t,ar,gpu,array,Cache,psutil,last_score
from p4684_panel import *

def length(x):
    return x.flatten(1).norm(dim=1)
def at_norm(x,amount):
    return x*(amount/length(x).clamp_min(1e-12))[:,None,None]

class Dose(Route):
    def changes(self,embedding):
        original=self.x
        diff=(original[self.donor]-original)*self.prefix[...,None]
        new=diff-embedding
        low=length(embedding)
        high=length(new)
        assert low.min()>0 and high.min()>0
        sign=t.randint(0,2,(s.H,),device='cuda').float()*2-1
        random=new*sign
        local=new*(embedding.norm(dim=-1,keepdim=True)/new.norm(dim=-1,keepdim=True).clamp_min(1e-12))
        shifts=dict(E=embedding,lowN=at_norm(new,low),local=local,lowRandom=at_norm(random,low),
                    N=new,rescue=diff,highE=embedding+at_norm(embedding,high),highRandom=embedding+random)
        info=dict(low=array(low),high=array(high),sign=array(sign),cos=array(t.nn.functional.cosine_similarity(
                   new.flatten(1),embedding.flatten(1),dim=1)))
        states={'base':original}
        for name,dx in shifts.items():
            states[name]=original+dx
            addback=name in ('rescue','highE','highRandom')
            v=states[name]-(states['E'] if addback else original)
            ref=high if addback or name=='N' else low
            info[name]=array(length(v))
            err=float(abs(length(v)/ref-1).max())
            assert err<.001,(name,err)
            self.errors['scale_'+name]=err
            if name=='local':
                err=float(((v.norm(dim=-1)-embedding.norm(dim=-1)).abs().amax(dim=1)/low).max())
                assert err<.001
                self.errors['local']=err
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
        check(self,'base',scores['base'],np.load(prior/'arms.npz')['0000'][ix])
        assert all(np.isfinite(x).all()for x in scores.values())
        np.savez(s.out/'arms.npz',**scores)
        write(s.out/'audit.json',dict(n=len(ix),indices=ix,errors=self.errors,peak_host=self.peak))
@t.no_grad()
def run():
    rows=read(B/f'{s.tag}.json')
    ix=[i for i in range(704) if (i//8)%2==0]
    dose=Dose([rows[i]for i in ix])
    dose.measure(ix)
if __name__=='__main__':
    runner.B=B
    old.verify(B/'seal.json')
    old.verify(B/'dose_lock.json')
    runner.start(run)
