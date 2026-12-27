"""Exploratory hs8 decomposition on opened rows. Re-execute the whole downstream path."""
from p4682_late import Late,check
from p4682_run import *

class Input(Late):
    def execute(self):
        previous=runner.verify(s.tag[0]+'l')
        a=np.load(previous/'arms.npz')
        de=self.x[self.j^4]-self.x
        assert (de*~self.prefix[...,None]).abs().max()==0
        states={'base':self.x}
        info={}
        s.log('inputs',1)
        for k in range(40):
            with s.layers(k) as (b,):
                if k==8:
                    x=self.x
                    delta=(x[self.j^4]-x)*self.prefix[...,None]
                    states.update(E=x+de,N=x+(delta-de),both=t.where(self.prefix[...,None],x[self.j^4],x))
                    for nm,v in [('E',de),('N',delta-de),('both',delta)]:
                        info[nm]=array(v.flatten(1).norm(dim=1))
                    info['cos']=array(F.cosine_similarity(de.flatten(1),(delta-de).flatten(1)))
                    del delta,de
                if k==28:
                    h={key:x[self.j,self.p] for key,x in states.items()}
                    check(self,'bridge28',h['both'],self.init)
                    h.update(cut=h['both'],ctrl=h['both'],keep=h['both'],ctrlkeep=h['both'])
                for key,x in states.items():
                    mem=[]
                    for j in self.j.split(32):
                        c=Cache()
                        x[j]=b(x[j],position_embeddings=s.rot,past_key_values=c if k>=28 else None,use_cache=False)
                        if k>=28:mem.append(c.full)
                    if k<28:continue
                    kv=tuple(t.cat(v) for v in zip(*mem))
                    if key=='base':original=kv
                    self.kv=tuple(t.where(self.prefix[:,None,:,None],v,z) for v,z in zip(kv,original))
                    if k>=36 or key in ('E','N'):
                        h[key]=self.advance(b,h[key])
                        continue
                    if key=='base':
                        basein=h[key]
                        h[key]=x[self.j,self.p]
                        mid=self.advance(b,basein,True)
                        g,u=feed(b,mid)
                        z0=g*u
                        check(self,'base',mid+down(b,z0),h[key])
                        continue
                    sel,ctrl=self.ids[k-28]
                    with np.load(self.dev.parent/(s.tag[0]+'t')/'sites.npz') as site:
                        good=site['activity'+str(k)]
                    ok=np.abs(good[0]/good[1]-1)<=.05
                    info['pairs'+str(k)]=ok
                    sel=sel[gpu(ok).bool()]
                    ctrl=ctrl[gpu(ok).bool()]
                    for q in ['both','cut','ctrl','keep','ctrlkeep']:
                        mid=self.advance(b,h[q],True)
                        g,u=feed(b,mid)
                        z=g*u
                        idx=sel if q in ('cut','keep') else ctrl
                        if q in ('cut','ctrl'):
                            z[:,idx]=z0[:,idx]
                        if q in ('keep','ctrlkeep'):
                            tmp=z0.clone()
                            tmp[:,idx]=z[:,idx]
                            z=tmp
                        h[q]=mid+down(b,z)
                self.peak=max(self.peak,psutil.Process().memory_info().peak_wset)
            s.log('B'+str(k),2+int(95*(k+1)/40))
        z={key:array(last_score(v)) for key,v in h.items()}
        for key in ('base','both'):check(self,key+'score',z[key],a[key])
        assert all(np.isfinite(x).all() for x in z.values())
        np.savez(s.out/'arms.npz',**z)
        np.savez(s.out/'components.npz',**info)
        write(s.out/'audit.json',dict(errors=self.errors,peak_host=self.peak,dev=sha(previous/'done.json'),n=len(self.p)))
@t.no_grad()
def run():
    Input().execute()
if __name__=='__main__':
    runner.B=B
    for nm in ['seal','retry','supplement','input_lock']:old.verify(B/(nm+'.json'))
    runner.start(run)
