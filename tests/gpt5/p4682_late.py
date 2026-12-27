"""Second factorial using only the locked bridge state + separately controlled late reads."""
from p4682_retry import check
from p4682_run import *
class Late(Run):
    def __init__(self):
        self.dev=runner.verify(s.tag[0])
        s.init_scores()
        rows=read(B/f'{s.tag}_test.json')
        self.x,self.last=runner.inputs([r['ids'] for r in rows])
        self.j=ar(len(rows))
        self.p=self.last
        self.mask=ar(s.W)[None,:]<=self.p[:,None]
        self.rot=tuple(v[0,self.p][:,None] for v in s.rot)
        self.prefix=ar(s.W)[None,:]<gpu([r['end'] for r in rows])[:,None]
        self.ids=gpu(np.load(self.dev/'units.npy'))
        self.init=gpu(np.load(self.dev/'path.npz')['bridge28'])
        self.errors={}
        self.sites={}
        self.peak=0
    def late(self,k,b,kv):
        a=self.arms
        for key,x in list(a.items()):
            if key in ['base','bridge']:
                self.kv=kv
            else:
                m=~self.prefix if key=='suffix' else self.prefix
                self.kv=tuple(t.where(m[:,None,:,None],v[self.j^4],v) if key not in ('K','V') or key==name else v
                              for name,v in zip('KV',kv))
            if k>=36 or key in ('bridge','late','K','V','suffix'):
                a[key]=self.advance(b,x)
                continue
            mid=self.advance(b,x,True)
            g,u=feed(b,mid)
            z=g*u
            if key=='base':
                sel,ctrl=self.ids[k-28]
                z0=z
            elif key=='both':
                self.sites[str(k)]=array(z[:,sel]-z0[:,sel])
            elif key in ('cut','ctrl'):
                idx=sel if key=='cut' else ctrl
                z[:,idx]=z0[:,idx]
            elif key in ('keep','ctrlkeep'):
                idx=sel if key=='keep' else ctrl
                tmp=z0.clone()
                tmp[:,idx]=z[:,idx]
                z=tmp
            elif key=='none':z=z0
            elif key=='restore':
                tmp=z[:,sel].clone()
                z[:,sel]=z0[:,sel]
                z[:,sel]=tmp
            a[key]=mid+down(b,z)
        self.kv=None
        check(self,'undo',a['both'],a['restore'])
        check(self,'base',a['base'],self.x[self.j,self.p])
    def execute(self):
        s.log('inputs',1)
        for k in range(40):
            with s.layers(k) as (block,):
                if k==28:
                    h=self.x[self.j,self.p]
                    check(self,'input',array(h),np.load(self.dev/'last.npy',mmap_mode='r')[28])
                    self.arms=dict(base=h,late=h)
                    self.arms.update({key:self.init for key in ['bridge','both','K','V','suffix','cut','ctrl','keep','ctrlkeep','none','restore']})
                mem=[]
                for x in self.x.split(32):
                    c=Cache()
                    x.copy_(block(x,position_embeddings=s.rot,past_key_values=c if k>=28 else None,use_cache=False))
                    if k>=28:mem.append(c.full)
                if k>=28:self.late(k,block,tuple(t.cat(v) for v in zip(*mem)))
                del mem
                self.peak=max(self.peak,psutil.Process().memory_info().peak_wset)
            s.log('B'+str(k),2+int(95*(k+1)/40))
        z={name:array(last_score(x)) for name,x in self.arms.items()}
        prior=np.load(self.dev/'arms.npz')
        for key in ('bridge','base'):check(self,key+'score',z[key],prior[key])
        assert all(np.isfinite(v).all() for v in z.values())
        np.savez(s.out/'arms.npz',**z)
        np.savez(s.out/'changes.npz',**self.sites)
        write(s.out/'audit.json',dict(errors=self.errors,peak_host=self.peak,dev=sha(self.dev/'done.json'),n=len(self.p)))
@t.no_grad()
def go2():Late().execute()
if __name__=='__main__':
    runner.B=B
    for name in ['seal','retry','supplement']:old.verify(B/(name+'.json'))
    runner.start(go2)
