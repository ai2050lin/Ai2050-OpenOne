"""Use native causal forward plus crossed final-state/cache trajectories, controlled position_ids."""
from p4684_route import Route,Cache,array,t,ar,gpu,runner,s,psutil,last_score,check
from p4685_panel import *
from itertools import product

class Map(Route):
    def __init__(self,rows):
        self.errors={}
        self.peak=0
        s.init_scores()
        self.x,self.p=runner.inputs([r['ids'] for r in rows])
        self.j=ar(len(rows))
        self.donor=self.j^gpu([1 if r['real'] else 2 for r in rows])
        self.mask=ar(s.W)[None,:]<=self.p[:,None]
        self.prefix=ar(s.W)[None,:]<gpu([r['end'] for r in rows])[:,None]
        pos=ar(s.W)[None,:]+gpu([r['gap']for r in rows])[:,None]*(~self.prefix)
        rope=type(s.net.model.rotary_emb)(config=s.net.config,device='cpu').cuda()
        big=rope(t.empty(1,s.W+16,s.H,device='cuda'),ar(s.W+16)[None])
        for v,u in zip(big,s.rot):check(self,'rope',v[:,:s.W],u)
        self.rope=tuple(v[0,pos] for v in big)
        self.rot=tuple(v[self.j,self.p][:,None]for v in self.rope)
        self.states={}
    def intervene(self,block,kv):
        for key,x in self.states.items():
            if key in ('K','V'):sel=self.prefix
            else:sel=(self.prefix&(key[1]=='1'))|(~self.prefix&(key[2]=='1'))
            self.kv=tuple(t.where(sel[:,None,:,None],v[self.donor],v)
                          if len(key)>1 or name==key else v for name,v in zip('KV',kv))
            self.states[key]=self.advance(block,x)
        self.kv=None
        h=self.x[self.j,self.p]
        check(self,'base',self.states['000'],h)
        check(self,'full',self.states['111'],h[self.donor])
    def execute(self,train):
        s.log('inputs',1)
        trace=np.lib.format.open_memmap(s.out/'last.npy',mode='w+',dtype='float32',shape=(41,len(self.p),s.H))
        trace[0]=array(self.x[self.j,self.p])
        for k in range(40):
            with s.layers(k) as (block,):
                if k==28:
                    h=self.x[self.j,self.p]
                    self.states={key:h if key[0]=='0' else h[self.donor] for key in
                                [''.join(b) for b in product('01',repeat=3)]+['K','V']}
                mem=[]
                if not k:ref=block(self.x[:4].clone(),position_embeddings=s.rot,use_cache=False)
                for j in self.j.split(32):
                    c=Cache()
                    self.x[j]=block(self.x[j],position_embeddings=tuple(v[j] for v in self.rope),
                                    past_key_values=c if k>=28 else None,use_cache=False)
                    if k>=28:mem.append(c.full)
                if not k:check(self,'normal',self.x[:4],ref)
                if k>=28:self.intervene(block,tuple(t.cat(v) for v in zip(*mem)))
                trace[k+1]=array(self.x[self.j,self.p])
                del mem
            self.peak=max(self.peak,psutil.Process().memory_info().peak_wset)
            s.log('B'+str(k),2+int(95*(k+1)/40))
        del trace
        scores={key:array(last_score(h)) for key,h in self.states.items()}
        check(self,'score',scores['000'],array(s.score(self.x,self.p)))
        if not train:check(self,'natural',scores['111'][1536:],scores['101'][1536:])
        assert all(np.isfinite(v).all() for v in scores.values())
        np.savez(s.out/'arms.npz',**scores)
        write(s.out/'audit.json',dict(errors=self.errors,n=len(self.p),peak_host=self.peak))

@t.no_grad()
def run():
    train=s.out.name.endswith('t')
    rows=read(B/(s.tag+('_dev' if train else '_test')+'.json'))
    if not train:
        old.verify(B/'forecast_lock.json')
        assert read(B/(s.tag+'_pred.json'))['digest']==sha(B/(s.tag+'_pred.npz'))
    Map(rows).execute(train)
if __name__=='__main__':
    runner.B=B
    old.verify(B/'seal.json')
    runner.start(run)
