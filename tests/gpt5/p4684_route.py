"""Full factorial at the last position. Only the intervention constructor reads spans."""
from p4682_run import Run,Cache,array,t,ar,gpu,runner,s,psutil,last_score,feed,down
from p4682_retry import check
from p4684_panel import *
from itertools import product

class Route(Run):
    def __init__(self,rows):
        self.errors={}
        self.peak=0
        s.init_scores()
        self.x,self.p=runner.inputs([r['ids'] for r in rows])
        self.j=ar(len(rows))
        self.donor=self.j^t.where(self.j<704,4,1)
        self.mask=ar(s.W)[None,:]<=self.p[:,None]
        self.rot=tuple(v[0,self.p][:,None] for v in s.rot)
        self.prefix=ar(s.W)[None,:]<gpu([r['end'] for r in rows])[:,None]
        spans=gpu([[j in sum(r['spans'],[]) for j in range(s.W)] for r in rows]).bool()
        self.material=spans|spans[self.donor]
        self.group=gpu(np.load(previous/s.tag[0]/'units.npy'))[:,0]
        self.states={}
        self.sites={}

    def launch_paths(self):
        h=self.x[self.j,self.p]
        for bits in product('01',repeat=4):
            self.states[''.join(bits)]=h if bits[0]=='0' else h[self.donor]
        self.states.update(K=h[self.donor],V=h[self.donor])

    def intervene(self,k,block,kv):
        for key,x in self.states.items():
            if key in ('K','V'):
                replace=self.material
            else:
                replace=t.zeros_like(self.prefix)
                for bit,mask in zip(key[1:],(self.material,self.prefix&~self.material,~self.prefix)):
                    if bit=='1':replace|=mask
            self.kv=tuple(t.where(replace[:,None,:,None],v[self.donor],v)
                          if len(key)>1 or name==key else v for name,v in zip('KV',kv))
            if k<36 and key in ('0000','1000','1110','1001','1111'):
                mid=self.advance(block,x,True)
                g,u=feed(block,mid)
                z=g*u
                self.sites[f'{key}_{k}']=array(z[:,self.group[k-28]])
                y=mid+down(block,z)
            else:
                y=self.advance(block,x)
            self.states[key]=y
        self.kv=None
        h=self.x[self.j,self.p]
        check(self,'base',self.states['0000'],h)
        check(self,'full',self.states['1111'],h[self.donor])

    def execute(self,train):
        s.log('inputs',1)
        trace=np.lib.format.open_memmap(s.out/'last.npy',mode='w+',dtype='float32',shape=(41,len(self.p),s.H))
        trace[0]=array(self.x[self.j,self.p])
        for k in range(40):
            with s.layers(k) as (block,):
                if k==28:self.launch_paths()
                mem=[]
                for x in self.x.split(32):
                    c=Cache()
                    x.copy_(block(x,position_embeddings=s.rot,past_key_values=c if k>=28 else None,use_cache=False))
                    if k>=28:mem.append(c.full)
                if k>=28:self.intervene(k,block,tuple(t.cat(v) for v in zip(*mem)))
                trace[k+1]=array(self.x[self.j,self.p])
                del mem
            self.peak=max(self.peak,psutil.Process().memory_info().peak_wset)
            s.log('B'+str(k),2+int(95*(k+1)/40))
        del trace
        scores={key:array(last_score(h)) for key,h in self.states.items()}
        check(self,'score',scores['0000'],array(s.score(self.x,self.p)))
        if train:
            a=np.load(previous/s.tag[0]/'arms.npz')
            for key,ref in [('0000','base'),('1111','free'),('1000','full')]:
                check(self,ref+'Old',scores[key],a[ref])
            check(self,'lateOld',scores['0110'],np.load(previous/(s.tag[0]+'l')/'arms.npz')['late'])
        else:
            check(self,'natural',scores['1111'][704:],scores['1001'][704:])
        assert all(np.isfinite(v).all() for v in scores.values())
        np.savez(s.out/'arms.npz',**scores)
        np.savez(s.out/'units.npz',**self.sites)
        write(s.out/'audit.json',dict(errors=self.errors,n=len(self.p),peak_host=self.peak))

@t.no_grad()
def run():
    train=s.out.name.endswith('t')
    rows=read(previous/f'{s.tag}_test.json' if train else B/f'{s.tag}.json')
    if not train:
        old.verify(B/'forecast_lock.json')
        doc=read(B/(s.tag+'_pred.json'))
        assert doc['digest']==sha(B/(s.tag+'_pred.npz'))
    Route(rows).execute(train)
if __name__=='__main__':
    runner.B=B
    old.verify(B/'seal.json')
    runner.start(run)
