"""Cross-slot role contrast at fixed order. Operate on final query only."""
from p4678_run import Run,array,feed,down,s,t,ar,gpu,runner,Cache,F,psutil,last_score
from p4679_panel import *
from transformers.models.glm.modeling_glm import apply_rotary_pos_emb as gr
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb as qr

def forecast(k,features,dev):
    a=gpu(np.load(dev/f'x{k}.npy'))
    z=gpu(np.load(dev/'target.npy'))
    w=F.normalize(a,dim=-1).mean(0)
    u=F.normalize(F.normalize(t.cat((a,features)),dim=-1)-w,dim=-1)
    sims=u.transpose(0,1)@u[:len(a)].permute(1,2,0)
    pred={}
    for key,v in [('bag',sims[:2]),('joint',sims)]:
        c=v.mean(0)
        K=(c+c.square())/2
        y=t.linalg.solve(K[:len(a)]+.1*t.eye(len(a),device='cuda'),z-z.mean(0))
        pred[key]=array(z.mean(0)+K[len(a):]@y)
    file=s.out/f'forecast{k}.npz'
    np.savez(file,**pred)
    write(s.out/f'forecast{k}.json',dict(hs=k,digest=sha(file),time=time.strftime('%F %T'),
        source=sha(dev/'done.json'),columns=['switch coefficient','opposite natural x11','dose -2:.5:2 x11']))

def avg(x,alt):
    return (x+x[alt])*.5

class Trial(Run):
    def __init__(self):
        self.test=sys.argv[2] in ('q','g')
        s.init_scores()
        split='test' if self.test else 'train'
        self.rows=read(B/f'{s.tag}_{split}.json')
        self.n=n=8*sum(len(r['names']) for r in read(B/'panel.json')[split])
        self.x,self.last=runner.inputs([r['ids'] for r in self.rows])
        self.all=ar(len(self.x))
        self.j=ar(n)
        self.alt=self.j^3
        self.p=p=self.last[:n]
        self.end=gpu([r['end'] for r in self.rows[:n]])
        self.slots=gpu([r['slots'] for r in self.rows[:n]])
        assert (self.slots==self.slots[self.alt]).all() and (p==p[self.alt]).all()
        self.start=self.rows[0]['start']
        self.rot=tuple(v[0,p][:,None] for v in s.rot)
        self.mask=ar(s.W)[None,:]<=p[:,None]
        self.d=gpu(np.load(U/(s.tag[0]+'t')/'operations.npz')['direct'])
        self.dev=runner.verify(s.tag[0]+'t') if self.test else None
        self.store=np.lib.format.open_memmap(s.out/'last.npy',mode='w+',dtype='float32',shape=(41,len(self.rows),s.H))
        self.mid,self.arms,self.diag,self.errors=[],{},{},{}
        self.peak=0

    def trace(self,k):
        h=self.x[self.all,self.last]
        self.store[k]=array(h)
        if k in (0,8,14,20):
            idx=ar(s.W)[None]
            def pool(mask):
                return t.bmm(F.normalize(mask.float(),p=1,dim=1)[:,None],self.x[:self.n])[:,0]
            e=self.end[:,None]
            x=t.stack([pool((idx>=self.start)&(idx<e)),pool((idx>e)&(idx<=self.p[:,None])),
                       self.x[self.j,self.slots[:,0]],self.x[self.j,self.slots[:,1]],h[:self.n]],1)
            np.save(s.out/f'x{k}.npy',array(x))
            if self.test:forecast(k,x,self.dev)
        return h[:self.n]

    def one(self,block,x,key,j,record=False):
        # Partner index is local, every chunk contains whole 8-row sets except pilot (4).
        alt=ar(len(j))^3
        a=block.self_attn
        h=block.input_layernorm(x)
        dim=a.head_dim
        q,k,v=[proj(h).view(len(j),-1,1,dim) for proj in (a.q_proj,a.k_proj,a.v_proj)]
        if hasattr(a,'q_norm'):
            q,k=a.q_norm(q),a.k_norm(k)
        rope=qr if s.tag=='qwen' else gr
        q,k=rope(q,k,*(u[j] for u in self.rot))
        K,V=[u[j] for u in self.kv]
        K[ar(len(j)),:,self.p[j]]=k[:,:,0]
        V[ar(len(j)),:,self.p[j]]=v[:,:,0]
        # Keep GQA heads grouped to avoid materializing repeated keys or values.
        b,g,w,d=K.shape
        logits=(q.reshape(b,g,-1,d)@K.transpose(-1,-2))*a.scaling
        p=t.softmax(logits.masked_fill(~self.mask[j,None,None,:],-t.inf),-1)
        if record:
            slots=self.slots[j,None,None,:].expand(b,g,p.shape[2],2)
            strength=p.gather(3,slots).reshape(b,-1,2)
            self.att.append(array(strength))
        if key[0]=='0':p=avg(p,alt)
        if key[1]=='0':V=avg(V,alt)
        mid=x+a.o_proj((p@V).reshape(b,-1))
        gate,up=feed(block,mid)
        if key=='gate':gate=avg(gate,alt)
        if key=='up':up=avg(up,alt)
        m=down(block,gate*up)
        if key[2:3]=='0':m=avg(m,alt)
        return mid+m,mid

    def window(self,block,k,h,after):
        name='E' if k<20 else 'L'
        start,end=(14,19) if name=='E' else (24,27)
        if k==start:
            for a in [f'{i:03b}' for i in range(8)]+['gate','up']:
                self.arms[name+a]=h
            if name=='L':self.arms['both']=self.arms['E000'].clone()
            pilot,_=self.one(block,h[:4],'111',self.j[:4])
            self.errors[name+'pilot']=float((pilot-after[:4]).abs().max())
            assert self.errors[name+'pilot']<.005
        self.att=[]
        for z,x in list(self.arms.items()):
            if z.startswith(name) or (z=='both' and name=='L'):
                key=z[1:] if z!='both' else '000'
                vals=[self.one(block,x[j],key,j,key=='111') for j in self.j.split(192)]
                y,m=[t.cat(a) for a in zip(*vals)]
                self.arms[z]=y
                self.diag[f'{k}_{z}']=array(t.stack([x@self.d,m@self.d,y@self.d],1)/self.d.square().sum())
                if key=='111':
                    self.diag[f'slots{k}']=np.concatenate(self.att)
                    self.errors[str(k)]=float((y-after).abs().max())
            else:
                self.arms[z]=self.advance(block,x)
        if k==end:
            base=self.arms[name+'000']
            loss=after-base
            a=self.project(loss)
            self.arms[name+'save']=base+a
            self.arms[name+'random']=base+F.normalize(t.randn_like(a))*a.norm(dim=1,keepdim=True)
            self.arms[name+'restore']=base+loss
            self.diag[name+'dose']=array(loss@self.d/self.d.square().sum())

    def execute(self):
        h=self.trace(0)
        s.log('inputs',1)
        for k in range(40):
            with s.layers(k) as (block,):
                # Use full prefix K,V for natural trajectories and all last-position interventions.
                mems=[]
                for ix in self.all.split(40):
                    c=Cache()
                    x=self.x[ix]
                    self.x[ix]=block(x,position_embeddings=s.rot,past_key_values=c if k>=14 else None,use_cache=False)
                    if k>=14:mems.append(c.full)
                self.kv=tuple(t.cat(vec) for vec in zip(*mems))
                after=self.trace(k+1)
                if not self.test and k in (14,24):
                    pilot,_=self.one(block,h[:4],'111',self.j[:4])
                    self.errors[str(k)]=float((pilot-after[:4]).abs().max())
                    assert self.errors[str(k)]<.005
                if self.test and (14<=k<20 or 24<=k<28):
                    self.window(block,k,h,after)
                else:
                    if k==28:
                        self.coeff=array((h[self.alt]-h)@self.d/self.d.square().sum())
                        for a in range(-4,5):
                            self.arms['d'+str(a)]=h+.5*a*self.d
                    for a,x in self.arms.items():
                        self.arms[a]=self.advance(block,x)
                self.kv=None
                h=after
                self.peak=max(self.peak,psutil.Process().memory_info().peak_wset)
            s.log('B'+str(k),2+int(94*(k+1)/40))
        self.store.flush()
        z=array(s.score(self.x,self.last))
        out={a:array(last_score(x)) for a,x in self.arms.items()}
        for a in ('d0','E111','L111','Erestore','Lrestore'):
            if a in out:self.errors[a]=float(abs(out[a]-z[:self.n]).max())
        print(self.errors,flush=True)
        write(s.out/'audit.json',dict(err=self.errors,n=self.n,rows=len(z),count=len(out)*self.n,cols=s.cols,
              peak_host=self.peak,H=s.H,heads=s.net.config.num_attention_heads,kv=s.net.config.num_key_value_heads))
        assert max(self.errors.values())<.005 and np.isfinite(z).all() and all(np.isfinite(x).all() for x in out.values())
        np.save(s.out/'scores.npy',z)
        np.savez(s.out/'arms.npz',**out)
        np.savez(s.out/'site.npz',**self.diag)
        np.save(s.out/'target.npy',np.column_stack([self.coeff,z[np.arange(self.n)^3],*[out['d'+str(a)] for a in range(-4,5)]]))

@t.no_grad()
def run():
    Trial().execute()

if __name__=='__main__':
    runner.B=B
    old.verify(B/'seal.json')
    runner.start(run)
