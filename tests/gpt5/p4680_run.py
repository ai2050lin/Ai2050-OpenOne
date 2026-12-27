"""Fixed-recipient contrasts at hs28. CUDA layer streaming, CPU-backed model files."""
from p4679_run import Run,array,feed,down,s,t,ar,gpu,runner,Cache,F,psutil,last_score
from p4680_panel import *
from pathlib import Path

def donor_map(rows):
    donors=[]
    for i,row in enumerate(rows):
        # Only material rows have a complete factorial. Others have no donor estimand.
        if row['kind']!='material':
            donors.append([i]*5)
            continue
        a,b=row['a'],row['b']
        inner=row['inner']
        source,target=(b,a) if inner else (a,b)
        other=[(target+k)%4 for k in (1,2,3) if (target+k)%4!=source]
        c,u=other[:2]
        def locate(x,y):
            outer,core=(y,x) if inner else (x,y)
            j=i//64*64+16*outer+4*core+i%4
            assert rows[j]['group']==row['group'] and rows[j]['inner']==inner
            return j
        donors.append([locate(u,target),locate(source,c),locate(u,c),locate(target,source),i^2])
    return gpu(donors)

def select_units(z,delta,norm):
    variation=delta.std(0)*norm
    activity=z.square().mean(0).sqrt()*norm
    selected=variation.topk(64).indices
    available=t.ones_like(activity,dtype=t.bool)
    available[selected]=False
    controls=[]
    for index in selected:
        match=(activity-activity[index]).abs().masked_fill(~available,t.inf).argmin()
        controls.append(match)
        available[match]=False
    ids=t.stack([selected,t.stack(controls)])
    assert ids.unique().numel()==128
    return ids,activity,variation

def forecast(dev,k,features):
    train=gpu(np.load(dev/f'x{k}.npy'))
    targets=gpu(np.load(dev/'targets.npy'))
    combined=F.normalize(t.cat([train,features]),dim=-1)
    center=combined[:len(train)].mean(0)
    diff=combined-center
    active=diff[:len(train)].norm(dim=-1).amax(0)>1e-5
    unit=F.normalize(diff,dim=-1)*active[None,:,None]
    gram=unit.transpose(0,1)@unit[:len(train)].permute(1,2,0)
    mean=targets.mean(0)
    preds={}
    for key,x in [('joint',gram),('bag',gram[:2])]:
        c=x.mean(0)
        kernel=(c+c.square())/2
        fit=t.linalg.solve(kernel[:len(train)]+.1*t.eye(len(train),device='cuda'),targets-mean)
        preds[key]=array(mean+kernel[len(train):]@fit)
    file=s.out/f'forecast{k}.npz'
    np.savez(file,**preds)
    write(s.out/f'forecast{k}.json',dict(hs=k,time=time.strftime('%F %T'),digest=sha(file),
              source=sha(dev/'done.json'),active=array(active).tolist()))

class Cross(Run):
    def __init__(self):
        self.test=sys.argv[2] in ('q','g')
        split='test' if self.test else 'train'
        doc=read(B/f'{s.tag}_{split}.json')
        self.rows=doc['rows']
        self.n=n=doc['n']
        s.init_scores()
        self.x,self.last=runner.inputs([r['ids'] for r in self.rows])
        self.all=ar(len(self.rows))
        self.j=ar(n)
        self.alt=self.j^1
        self.p=p=self.last[:n]
        self.mask=ar(s.W)[None,:]<=p[:,None]
        self.rot=tuple(v[0,p][:,None] for v in s.rot)
        self.d=gpu(np.load(U/(s.tag[0]+'t')/'operations.npz')['direct'])
        self.dev=runner.verify(s.tag[0]+'t') if self.test else None
        self.donors=donor_map(self.rows[:n])
        self.site={'donors':array(self.donors)}
        self.errors={}
        self.arms={}
        self.peak=0
        self.store=np.lib.format.open_memmap(s.out/'last.npy',mode='w+',dtype='float32',shape=(41,len(self.rows),s.H))

    def trace(self,k):
        h=self.x[self.all,self.last]
        self.store[k]=array(h)
        if k in (0,8,20):
            idx=ar(s.W)[None]
            e=gpu([r['end'] for r in self.rows[:self.n]])
            slots=gpu([r['slot'] for r in self.rows[:self.n]])
            def pool(mask):
                w=F.normalize(mask.float(),p=1,dim=1)
                return t.bmm(w[:,None],self.x[:self.n])[:,0]
            x=t.stack([pool((idx>=self.rows[0]['start'])&(idx<e[:,None])),
                       pool((idx>e[:,None])&(idx<=self.p[:,None])),
                       self.x[self.j,e-1],self.x[self.j,slots],h[:self.n]],1)
            np.save(s.out/f'x{k}.npy',array(x))
            if self.test:forecast(self.dev,k,x)
        return h[:self.n]

    def prepare(self,h):
        delta=h[self.alt]-h
        shared=self.project(delta)
        residual=delta-shared
        length=residual.norm(dim=1,keepdim=True)
        def match(v):return F.normalize(v)*length
        random=t.randn_like(residual)
        noise=match(random-self.project(random))
        arms=self.arms
        arms.update(base=h,A=h+shared,R=h+residual,joint=h+shared+residual,
                    half=h+shared+.5*residual,negative=h+shared-residual,
                    noise=h+shared+noise,plus=h+self.d,undo=h+shared+residual-delta)
        self.site.update(length=array(length[:,0]),alpha=array(delta@self.d/self.d.square().sum()))
        for k,index in zip(['ut','sc','uc','ts','order'],self.donors.T):
            v=residual[index]
            arms[k]=h+shared+match(v)
            if k in ['ut','uc']:
                arms[k+'Raw']=h+shared+v
                arms[k+'Only']=h+match(v)
        self.errors['orthogonal']=float(F.cosine_similarity(residual,self.d[None]).abs().max())
        self.errors['matched']=max(float(((arms[k]-arms['A']).norm(dim=1)-length[:,0]).abs().max()) for k in ['ut','sc','uc','ts','order','noise'])
        self.errors['swap']=float((arms['joint']-h[self.alt]).abs().max())

    def neurons(self,block,mid):
        g,u=feed(block,mid)
        base=g*u
        weights=block.mlp.down_proj.weight
        col=weights.norm(dim=0)
        for name in ['plus','joint']:
            x=self.advance(block,self.initial[name],True)
            gate,up=feed(block,x)
            z=gate*up
            diff=z-base
            if name=='plus':
                if self.test:
                    ids=gpu(np.load(self.dev/'site.npz')['ids'])
                else:
                    ids,activity,variation=select_units(base,diff,col)
                    self.site.update(variation=array(variation),activity=array(activity))
                self.site.update(ids=array(ids),norm=array(col),gate=array(g[:,ids[0]]),up=array(u[:,ids[0]]))
                self.response=array(diff[:,ids[0]])
                np.save(s.out/'plus_products.npy',array(diff))
            select,control=ids
            self.site[name+'Gate']=array(gate[:,select])
            self.site[name+'Up']=array(up[:,select])
            self.site[name+'Control']=array(diff[:,control])
            self.site[name+'Delta']=array(diff[:,select])
            for key,index,replace in [('cut',select,base[:,select]),('control',control,base[:,control]),
                                     ('gate',select,g[:,select]*up[:,select]),
                                     ('up',select,gate[:,select]*u[:,select]),('restore',select,z[:,select])]:
                y=z.clone()
                y[:,index]=base[:,index]
                y[:,index]=replace
                self.arms[name+key]=x+down(block,y)
                del y
            self.errors[name+'native']=float((self.arms[name+'restore']-self.arms[name]).abs().max())

    def execute(self):
        h=self.trace(0)
        s.log('inputs',1)
        for k in range(40):
            with s.layers(k) as (block,):
                mems=[]
                for ix in self.all.split(40):
                    c=Cache()
                    self.x[ix]=block(self.x[ix],position_embeddings=s.rot,past_key_values=c if k>=28 else None,use_cache=False)
                    if k>=28:mems.append(c.full)
                self.kv=tuple(t.cat(v) for v in zip(*mems))
                after=self.trace(k+1)
                if k==28:
                    replay=self.advance(block,h)
                    self.errors['pilot']=float((replay[:4]-after[:4]).abs().max())
                    assert self.errors['pilot']<.005
                    mid=self.advance(block,h,True)
                    self.prepare(h)
                    self.initial={a:self.arms[a] for a in ['joint','plus']}
                for a,x in self.arms.items():
                    self.arms[a]=self.advance(block,x)
                if k==28:
                    self.neurons(block,mid)
                    del self.initial,mid,replay
                h=after
                self.kv=None
                self.peak=max(self.peak,psutil.Process().memory_info().peak_wset)
            s.log('B'+str(k),2+int(94*(k+1)/40))
        self.store.flush()
        z=array(s.score(self.x,self.last))
        out={a:array(last_score(x)) for a,x in self.arms.items()}
        for a in ['base','undo']:
            self.errors[a]=float(abs(out[a]-z[:self.n]).max())
        for a in ['plus','joint']:
            self.errors[a+'restore']=float(abs(out[a+'restore']-out[a]).max())
        if self.test:
            replay=[r['old'] for r in self.rows[:self.n] if 'old' in r]
            obj=prior/s.tag[0]
            self.errors['prior']=float(abs(z[self.n-len(replay):self.n]-np.load(obj/'scores.npy')[replay]).max())
            self.errors['prior_plus']=float(abs(out['plus'][-len(replay):]-np.load(obj/'arms.npz')['d2'][replay]).max())
        keys=['base','A','R','joint','ut','sc','uc','plus','half','noise']
        targets=np.column_stack([*[out[k] for k in keys],self.response])
        print(self.errors,flush=True)
        write(s.out/'audit.json',dict(errors=self.errors,n=self.n,rows=len(z),arms=len(out),columns=keys,
               cols=s.cols,peak_host=self.peak,H=s.H,units=block.mlp.down_proj.in_features))
        assert max(self.errors.values())<.005 and np.isfinite(z).all() and all(np.isfinite(v).all() for v in out.values())
        np.save(s.out/'scores.npy',z)
        np.save(s.out/'targets.npy',targets)
        np.savez(s.out/'arms.npz',**out)
        np.savez(s.out/'site.npz',**self.site)

@t.no_grad()
def run():
    Cross().execute()

if __name__=='__main__':
    runner.B=B
    old.verify(B/'seal.json')
    runner.start(run)
