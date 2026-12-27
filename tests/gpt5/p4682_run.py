"""Causal bridge from a material permutation into the query, then through late MLP groups."""
from p4680_run import Run,array,feed,down,s,t,ar,gpu,runner,Cache,F,psutil,last_score
from p4682_panel import *

class Exchange:
    def __init__(self,kv,mask,mode):
        self.kv=kv
        self.mask=mask[:,None,:,None]
        self.mode=mode
    def update(self,k,v,*args,**kw):
        return tuple(t.where(self.mask,other,x) if name in self.mode else x
                     for name,other,x in zip('kv',self.kv,(k,v)))

def units(block,base,src,dst):
    W=block.mlp.down_proj.weight
    up=s.head.split(list(map(len,s.cols)))
    dirs=t.stack([z.mean(0) for z in up])@W
    scale=(dirs[dst]-dirs[src]).abs()
    activity=base.square().mean(0).sqrt()*W.norm(dim=0)
    rating=((base[ar(len(base))^4]-base).abs()*scale).mean(0)
    selected=rating.topk(128).indices
    avail=t.ones_like(activity,dtype=t.bool)
    avail[selected]=False
    ctrl=[]
    for i in selected:
        j=(activity-activity[i]).abs().masked_fill(~avail,t.inf).argmin()
        ctrl.append(j)
        avail[j]=False
    pair=t.stack([selected,t.stack(ctrl)])
    assert pair.unique().numel()==256
    return array(pair),array(activity[pair]),array(rating[pair])

def forecasts(k,x,dev):
    train=gpu(np.load(dev/f'x{k}.npy'))
    Y=gpu(np.load(dev/'targets.npy'))
    z=F.normalize(t.cat([train,x]),dim=-1)
    a=len(train)
    centered=z-z[:a].mean(0)
    v=F.normalize(centered,dim=-1)*(centered[:a].norm(dim=-1).amax(0)>1e-5)[None,:,None]
    # Order-only uses first and second mention, structured uses queried and other.
    j=ar(len(v))
    flip=(j//8)%2==1
    v=t.cat([v,t.where(flip[:,None,None],v[:,5:7].flip(1),v[:,5:7])],1)
    sims=v.transpose(0,1)@v[:a].permute(1,2,0)
    pred={}
    for key,idx in dict(role=[0,1,2,5,6],order=[0,1,2,3,4],bag=[0,1],shuffle=[0,1,2,7,8]).items():
        c=sims[idx].mean(0)
        kernel=.5*(c+c.square())
        w=t.linalg.solve(kernel[:a]+.1*t.eye(a,device='cuda'),Y-Y.mean(0))
        pred[key]=array(Y.mean(0)+kernel[a:]@w)
    pred['constant']=array(Y.mean(0).expand(len(x),-1))
    path=s.out/f'forecast{k}.npz'
    np.savez(path,**pred)
    write(path.with_suffix('.json'),dict(time=time.strftime('%F %T'),digest=sha(path),source=sha(dev/'done.json')))

def kl_compare(states):
    # Compute forward KL(clean || intervention) over the complete vocabulary.
    w=s.load('lm_head.weight')
    y={k:s.net.model.norm(x) for k,x in states.items()}
    ans={k:[] for k in y if k!='base'}
    for j in ar(len(y['base'])).split(24):
        p=t.log_softmax(y['base'][j]@w.T,1)
        prob=p.exp()
        for key in ans:
            q=t.log_softmax(y[key][j]@w.T,1)
            ans[key].append((prob*(p-q)).sum(1))
    return {key:array(t.cat(v)) for key,v in ans.items()}

class Bridge(Run):
    def __init__(self):
        self.test=sys.argv[2] in ('q','g')
        self.dev=runner.verify(s.tag[0]+'t') if self.test else None
        split='test' if self.test else 'train'
        rows=read(B/f'{s.tag}_{split}.json')
        s.init_scores()
        self.x,self.last=runner.inputs([r['ids'] for r in rows])
        self.n=n=len(rows)
        self.j=ar(n)
        self.p=self.last
        self.mask=ar(s.W)[None,:]<=self.p[:,None]
        self.rot=tuple(v[0,self.p][:,None] for v in s.rot)
        self.end=gpu([r['end'] for r in rows])
        self.slot=gpu([r['slot'] for r in rows])
        self.prefix=ar(s.W)[None,:]<self.end[:,None]
        self.name=self.prefix&(ar(s.W)[None,:]>=rows[0]['start'])
        self.mats=gpu([[[j in span for j in range(s.W)] for span in r['spans']] for r in rows])
        self.source=gpu([r['source'] for r in rows])
        self.target=gpu([r['goal'] for r in rows])
        self.oldix=[r['prior'] for r in rows]
        self.d=gpu(np.load(U/(s.tag[0]+'t')/'operations.npz')['direct'])
        self.paths={}
        self.arms={}
        self.errors={}
        self.store=np.lib.format.open_memmap(s.out/'last.npy',mode='w+',dtype='float32',shape=(41,n,s.H))
        self.peak=0
        self.sites={}
        self.tracepath={}
        self.ids=np.load(self.dev/'units.npy') if self.test else []
    def trace(self,k):
        h=self.x[self.j,self.p]
        self.store[k]=array(h)
        if k in (0,8,20):
            def mean(mask):
                return (F.normalize(mask.float(),p=1,dim=1)[:,None]@self.x)[:,0]
            role=self.j%2
            order=self.j//2%2
            v=t.stack([mean(self.name),mean(self.mask&~self.prefix),self.x[self.j,self.slot],
                      *[mean(self.mats[self.j,f]) for f in [order,1-order,role,1-role]]],1)
            np.save(s.out/f'x{k}.npy',array(v))
            if self.test:forecasts(k,v,self.dev)
        if k in (8,20,28,36,40):
            self.sites['role'+str(k)]=array(self.x[self.j,self.slot])
            self.sites['material'+str(k)]=array(self.x[self.j,(self.mats[self.j,self.j%2]*ar(s.W)).amax(1)])
        return h
    def early(self,k,block):
        if k in (8,20):
            if k==8:
                self.paths={a:self.x.clone() for a in ['bridge','K','V']}
            else:
                self.paths['early']=self.paths['bridge'].clone()
                self.paths['middle']=self.x.clone()
        for j in self.j.split(32):
            cache=Cache()
            x=self.x[j]
            native=block(x,position_embeddings=s.rot,past_key_values=cache,use_cache=False)
            kv=tuple(u[ar(len(j))^4] for u in cache.full)
            self.x[j]=native
            for key,v in self.paths.items():
                mode={'K':'k','V':'v','early':''}.get(key,'kv')
                donor=kv if mode else cache.full
                temp=Exchange(donor,self.prefix[j],mode or 'kv')
                z=block(v[j],position_embeddings=s.rot,past_key_values=temp,use_cache=False)
                # Prefix queries cannot see suffix; their states are discarded each step.
                v[j]=t.where(self.prefix[j,:,None],native,z)
            if k==8 and j[0].item()==0:
                u=block(x,position_embeddings=s.rot,past_key_values=Exchange(cache.full,self.prefix[j],'kv'),use_cache=False)
                self.check('noop',u,native)
        for key,x in self.paths.items():
            self.tracepath[key+str(k+1)]=array(x[self.j,self.p])
    def check(self,name,a,b):
        err=float((a-b).abs().max())
        assert err<.005,(name,err)
        self.errors[name]=max(err,self.errors.get(name,0.))
    def prepare(self,h):
        self.arms={k:v[self.j,self.p] for k,v in self.paths.items()}
        self.paths.clear()
        delta=h[self.j^1]-h
        A=self.project(delta)
        r=delta-A
        order=h+A+F.normalize(r[self.j^2],dim=1)*r.norm(dim=1,keepdim=True)
        for k in ['order','text','tail','both','textK','textV','tailK','tailV']:
            self.arms[k]=order
        self.arms.update(base=h,full=h[self.j^4],free=h[self.j^4],joint=h[self.j^1],reverse=h[self.j^2])
        for k in ['cut','keep','ctrl','ctrlkeep','none','restore']:
            self.arms[k]=self.arms['bridge']
        for k in ['zero','remove','retain','match','matchkeep']:
            self.arms[k]=h
    def late(self,k,block,after):
        kv=self.kv
        a=self.arms
        for key,x in list(a.items()):
            mask={'text':self.prefix,'tail':~self.prefix,'both':self.mask,'reverse':self.mask,'free':self.mask}.get(key.rstrip('KV'))
            if mask is not None:
                j=self.j^(4 if key=='free' else 2)
                self.kv=tuple(t.where(mask[:,None,:,None],v[j],v) if key[-1] not in 'KV' or key[-1]==name else v
                              for name,v in zip('KV',kv))
            else:self.kv=kv
            if 28<=k<36 and key in ('base','bridge','cut','keep','ctrl','ctrlkeep','none','restore','zero','remove','retain','match','matchkeep'):
                mid=self.advance(block,x,True)
                g,u=feed(block,mid)
                z=g*u
                if key=='base':
                    z0=z
                    if not self.test:
                        ids,act,rating=units(block,z,self.source,self.target)
                        self.ids.append(ids)
                        self.sites['activity'+str(k)]=act
                        self.sites['rating'+str(k)]=rating
                    sel,ctrl=gpu(self.ids[k-28])
                    self.sites['nat'+str(k)]=array(z[:,sel])
                    self.sites['swap'+str(k)]=array(swap[:,sel])
                    self.sites['ctl'+str(k)]=array(z[:,ctrl])
                    self.sites['swapctl'+str(k)]=array(swap[:,ctrl])
                elif key=='bridge':swap=z
                elif key in ('cut','ctrl','remove','match'):
                    idx=sel if key in ('cut','remove') else ctrl
                    z[:,idx]=z0[:,idx] if key in ('cut','ctrl') else 0
                elif key in ('keep','ctrlkeep','retain','matchkeep'):
                    idx=sel if key in ('keep','retain') else ctrl
                    zz=z0.clone() if key in ('keep','ctrlkeep') else t.zeros_like(z)
                    zz[:,idx]=z[:,idx]
                    z=zz
                elif key=='none':z=z0
                elif key=='zero':z=t.zeros_like(z)
                elif key=='restore':
                    saved=z[:,sel].clone()
                    z[:,sel]=z0[:,sel]
                    z[:,sel]=saved
                a[key]=mid+down(block,z)
            else:a[key]=self.advance(block,x)
        self.kv=None
        self.check('base',a['base'],after)
        self.check('reverse',a['reverse'],after[self.j^2])
        self.check('free',a['free'],after[self.j^4])
        self.check('restore',a['restore'],a['bridge'])
        for name in ['bridge','cut','keep','none','ctrl']:
            self.tracepath[name+str(k+1)]=array(a[name])
    def run(self):
        h=self.trace(0)
        s.log('inputs',1)
        for k in range(40):
            with s.layers(k) as (block,):
                if k<8:
                    for x in self.x.split(32):x.copy_(s.block(block,x))
                elif k<28:self.early(k,block)
                else:
                    if k==28:self.prepare(h)
                    mem=[]
                    for j in self.j.split(32):
                        cache=Cache()
                        self.x[j]=block(self.x[j],position_embeddings=s.rot,past_key_values=cache,use_cache=False)
                        mem.append(cache.full)
                    self.kv=tuple(t.cat(v) for v in zip(*mem))
                    del mem
                h=self.trace(k+1)
                if k>=28:self.late(k,block,h)
                if k==7:
                    self.check('mask',self.x[self.j,self.end-1],self.x[self.j^1,self.end-1])
                self.peak=max(self.peak,psutil.Process().memory_info().peak_wset)
            s.log('B'+str(k),2+int(90*(k+1)/40))
        self.store.flush()
        out={a:array(last_score(x)) for a,x in self.arms.items()}
        self.check('read',out['base'],array(s.score(self.x,self.p)))
        if not self.test:
            z=np.load(prev/s.tag[0]/'arms.npz')
            for name in ['base','joint','order']:
                self.check('original'+name,out[name],z[name][self.oldix])
        np.save(s.out/'units.npy',np.array(self.ids))
        np.savez(s.out/'arms.npz',**out)
        np.savez(s.out/'sites.npz',**self.sites)
        np.savez(s.out/'path.npz',**self.tracepath)
        np.save(s.out/'targets.npy',np.column_stack([out[a] for a in ['base','bridge','cut','keep','K','V','order','both']]))
        s.log('vocab',95)
        kl=kl_compare({k:self.arms[k] for k in ['base','zero','retain','remove','match','matchkeep']})
        np.savez(s.out/'kl.npz',**kl)
        write(s.out/'audit.json',dict(errors=self.errors,n=self.n,peak_host=max(self.peak,psutil.Process().memory_info().peak_wset),cols=s.cols,
                map='cuda:0 one FP32 block at a time, CPU-backed original weights',vocab=s.net.config.vocab_size))
@t.no_grad()
def go():Bridge().run()
if __name__=='__main__':
    runner.B=B
    old.verify(B/'seal.json')
    runner.start(go)
