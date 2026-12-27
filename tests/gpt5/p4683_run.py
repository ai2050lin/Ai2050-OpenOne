"""B28 intervention, receiver cache crosses and signed input predictions."""
from p4680_run import Run,feed,down,s,t,ar,gpu,array,runner,Cache,F,psutil,last_score
from p4683_panel import *

def forecast(k,x,fit):
    n=1536
    y=gpu(fit['target'])
    u=t.cat([gpu(np.load(dev/s.tag[0]/f'x{k}.npy')[:n]),x])
    def gram(v):
        v=F.normalize(v,dim=-1)
        z=F.normalize(v-v[:n].mean(0),dim=-1)
        return z@z[:n].T
    vals=[gram(v) for v in u.unbind(1)]
    pool=gpu(fit['tok'])
    form,order=gpu(fit['pos']).T
    def material(index):
        return [gram(pool[ar(len(pool)),index^i]) for i in range(2)]
    def combine(parts):
        c=sum(parts)/len(parts)
        kernel=(c+c.square())*.5
        w=t.linalg.solve(kernel[:n]+.1*t.eye(n,device='cuda'),y-y.mean(0))
        return array(y.mean(0)+kernel[n:]@w)
    mat=material(form)
    def aug(pair):return vals+pair+pair+[pair[1]]
    result=dict(mean=combine(vals[:2]),plain=combine(vals),lex=combine(mat),role=combine(aug(mat)),
                position=combine(aug(material(order))),shuffle=combine(aug(material(gpu(fit['scramble'])))),
                constant=array(y.mean(0).repeat(len(x),1)))
    path=s.out/f'forecast{k}.npz'
    np.savez(path,**result)
    write(path.with_suffix('.json'),dict(time=time.strftime('%F %T'),digest=sha(path),train=n,rows=len(x)))

class Graph(Run):
    def __init__(self):
        doc=read(B/f'{s.tag}.json')
        self.rows=doc['rows']
        self.n=n=doc['n']
        s.init_scores()
        self.fit=np.load(B/f'{s.tag}_fit.npz')
        self.d=gpu(self.fit['d'])
        self.x,self.last=runner.inputs([r['ids'] for r in self.rows])
        self.all=ar(len(self.rows))
        self.j=ar(n)
        self.p=p=self.last[:n]
        self.rot=tuple(v[0,p][:,None] for v in s.rot)
        idx=ar(s.W)[None,:]
        self.mask=idx<=p[:,None]
        self.e=gpu([r['end'] for r in self.rows[:n]])
        self.slots=gpu([r['slot'] for r in self.rows[:n]])
        self.body=(idx>=self.rows[0]['start'])&(idx<self.e[:,None])
        self.tail=(idx>=self.e[:,None])&(idx<p[:,None])
        self.arms={}
        self.errors={}
        self.site={}
        self.peak=0
        self.store=np.lib.format.open_memmap(s.out/'last.npy',mode='w+',dtype='f',shape=(41,len(self.rows),s.H))
    def trace(self,k):
        h=self.x[self.all,self.last]
        self.store[k]=array(h)
        if k in (0,8,20):
            def avg(m):return t.bmm(F.normalize(m.float(),p=1,dim=1)[:,None],self.x[:self.n])[:,0]
            x=t.stack([avg(self.body),avg((ar(s.W)[None,:]>self.e[:,None])&self.mask),
                self.x[self.j,self.e-1],self.x[self.j,self.slots],h[:self.n]],1)
            np.save(s.out/f'x{k}.npy',array(x))
            forecast(k,x,self.fit)
        return h[:self.n]
    def check(self,key,x,y):
        err=float((x-y).abs().max())
        self.errors[key]=err
        assert err<.005,(key,err)
    def start(self,h):
        j=self.j
        delta=h[j^1]-h
        a=self.project(delta)
        r=delta-a
        q=r[j^2]
        v=F.normalize(q,dim=1)
        size=r.norm(dim=1,keepdim=True)
        order=(j//2)%2
        mean=gpu(self.fit['mu'])
        sign=(1-2*(j%2))[:,None]
        left=mean[order^1]*sign
        right=mean[order]*sign
        def reflection(x,k):
            b=gpu(self.fit[k])
            return x-2*(x@b)@b.T
        random=t.randn_like(v)
        vectors=dict(order=v,rot=reflection(v,'raw'),shift=v-left+right,
              align=reflection(v-left,'basis')+right,sham=reflection(v-left,'sham')+right,
              noise=random-self.project(random))
        self.arms.update(R=h+r,J=h+delta,raw=h+a+q,plus=h+self.d,reverse=h[j^2])
        self.check('joint',self.arms['J'],h[j^1])
        for k,x in vectors.items():
            w=F.normalize(x-self.project(x),dim=1)*size
            self.check('norm_'+k,w.norm(dim=1),size[:,0])
            self.site['cos_'+k]=array(F.cosine_similarity(w,r))
            self.arms[k]=h+a+w
        self.site.update(R=array(r),A=array(a))
    def joint(self,block,h,mid,after):
        sel=gpu(self.fit['sel']).long()
        ids=sel.flatten()
        baseg,baseu=feed(block,mid)
        z0=baseg*baseu
        self.site.update(g0=array(baseg[:,ids]),u0=array(baseu[:,ids]))
        self.check('calibration',mid+down(block,z0),after)
        self.arms.update(noBlock=h,noMLP=mid,restore=mid+down(block,z0))
        for label,index in zip(['sel','ctrl'],sel):
            isolated=t.zeros_like(z0)
            isolated[:,index]=z0[:,index]
            self.arms['drop'+label]=mid+down(block,z0-isolated)
            self.arms['only'+label]=mid+down(block,isolated)
        for key in ['plus','order']:
            x=self.initial[key]
            real=self.advance(block,x,True)
            self.site[key+'attention']=array((real-x)-(mid-h))
            for att,center in enumerate([mid+(x-h),real]):
                g,u=feed(block,center)
                self.site[key+str(att)+'g']=array(g[:,ids])
                self.site[key+str(att)+'u']=array(u[:,ids])
                for on_g in [0,1]:
                    for on_u in [0,1]:
                        term=(g if on_g else baseg)*(u if on_u else baseu)
                        self.arms[key+str(att)+str(on_g)+str(on_u)]=center+down(block,term)
                if att:
                    self.check(key+'native',self.arms[key+'111'],self.arms[key])
                    change=g*u-z0
                    self.arms[key+'rescue']=center+down(block,z0+change)
                    self.check(key+'rescue',self.arms[key+'rescue'],self.arms[key])
                    for label,index in zip(['sel','ctrl'],sel):
                        z=g*u
                        z[:,index]=z0[:,index]
                        self.arms[key+'cut'+label]=center+down(block,z)
                    if key=='plus':np.save(s.out/'delta.npy',array(change))
        self.arms['zero']=after
    def cross(self,block,k):
        original=self.kv
        for name,mask in [('body',self.body),('tail',self.tail),('all',self.body|self.tail)]:
            moved=tuple(t.where(mask[:,None,:,None],v[self.j^2],v[:self.n]) for v in original)
            for flags in ['K','V','KV']:
                self.kv=tuple(v if letter in flags else o for letter,v,o in zip('KV',moved,original))
                key=name+flags
                self.arms[key]=self.advance(block,self.initial['order'] if k==28 else self.arms[key])
            if name=='all':
                self.arms['reverse']=self.advance(block,self.arms['reverse'])
        self.kv=original
    def full_kl(self,h):
        # Normalize full-vocabulary distributions, chunking rows to bound peak memory.
        W=s.load('lm_head.weight')
        vec=s.net.model.norm(h)
        res={}
        for key in ['dropsel','dropctrl','onlysel','onlyctrl','noBlock','noMLP','plus','order','align','J']:
            y=s.net.model.norm(self.arms[key])
            scores=[]
            for j in self.j.split(40):
                ref=F.log_softmax(vec[j]@W.T,dim=-1)
                alt=F.log_softmax(y[j]@W.T,dim=-1)
                scores.append((ref.exp()*(ref-alt)).sum(-1))
            res[key]=array(t.cat(scores))
        np.savez(s.out/'kl.npz',**res)
    def execute(self):
        h=self.trace(0)
        s.log('inputs',1)
        for k in range(40):
            with s.layers(k) as (block,):
                mems=[]
                for ix in self.all.split(32):
                    c=Cache()
                    self.x[ix]=block(self.x[ix],position_embeddings=s.rot,past_key_values=c if k>=28 else None,use_cache=False)
                    if k>=28:mems.append(c.full)
                self.kv=tuple(t.cat(v) for v in zip(*mems))
                del mems,c
                after=self.trace(k+1)
                if k==28:
                    self.check('pilot',self.advance(block,h)[:8],after[:8])
                    mid=self.advance(block,h,True)
                    self.start(h)
                    self.initial={a:self.arms[a] for a in ['plus','order']}
                if k>=28:
                    for a in list(self.arms):
                        if a!='reverse' and not a.startswith(('body','tail','all')):
                            self.arms[a]=self.advance(block,self.arms[a])
                    self.cross(block,k)
                    if k==28:
                        self.joint(block,h,mid,after)
                        del self.initial,mid
                    if k in [28,31,35,39]:
                        for key in ['plus','J','order','align','allKV','plus000','order000']:
                            self.site[f'hs{k+1}_{key}']=array((self.arms[key]-after).norm(dim=1))
                h=after
                self.kv=None
                self.peak=max(self.peak,psutil.Process().memory_info().peak_wset)
            s.log('B'+str(k),2+int(91*(k+1)/40))
        self.store.flush()
        z=array(s.score(self.x,self.last))
        out={a:array(last_score(x)) for a,x in self.arms.items()}
        self.check('base',gpu(out['zero']),gpu(z[:self.n]))
        self.check('restore',gpu(out['restore']),gpu(z[:self.n]))
        self.check('reverse',gpu(out['reverse']),gpu(z[:self.n])[self.j^2])
        for a in ['order','plus']:self.check(a+'back',gpu(out[a+'rescue']),gpu(out[a]))
        assert all(np.isfinite(x).all() for x in out.values())
        np.save(s.out/'scores.npy',z)
        np.savez(s.out/'arms.npz',**out)
        np.savez(s.out/'site.npz',**self.site)
        s.log('full_KL',95)
        self.full_kl(h)
        write(s.out/'audit.json',dict(errors=self.errors,arms=list(out),columns=s.cols,peak_host=self.peak))
@t.no_grad()
def run():
    Graph().execute()
if __name__=='__main__':
    old.verify(B/'seal.json')
    runner.B=B
    runner.start(run)
