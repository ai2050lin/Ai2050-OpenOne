"""Only change B0 control indices to 4 gap-zero rows for the new inner-only layout."""
from p4685_route import *
class Clarity(Map):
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
                if not k:ref=block(self.x[[0,1,4,5]].clone(),position_embeddings=s.rot,use_cache=False)
                for j in self.j.split(32):
                    c=Cache()
                    self.x[j]=block(self.x[j],position_embeddings=tuple(v[j] for v in self.rope),
                                    past_key_values=c if k>=28 else None,use_cache=False)
                    if k>=28:mem.append(c.full)
                if not k:check(self,'normal',self.x[[0,1,4,5]],ref)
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


def run():
    from p4685_route import runner,s,t,Map
    runner.B=B
    old.verify(B/'seal.json')
    old.verify(B/'extra_lock.json')
    @t.no_grad()
    def go():
        assert sha(B/f'{s.tag}_extrapred.npy')==read(B/f'{s.tag}_extrapred.json')['digest']
        rows=read(B/f'{s.tag}_extra.json')
        assert all(not rows[i]['gap'] for i in [0,1,4,5])
        x=Clarity(rows)
        x.donor=x.j^t.as_tensor([0 if r['real']else 1 for r in rows],device='cuda')
        x.execute(True)
    runner.start(go)

if __name__=='__main__':
    old.verify(B/'retry.json')
    run()
