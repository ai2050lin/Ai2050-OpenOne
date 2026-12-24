from p4592_tables import *
import torch
from torch import nn
def features(d):
    panel=jsonread(D/'panel.json');rows=panel['rows'];p=np.load(d/'features.npz')
    src=np.array([donors(g,j)for g in np.r_[idx('dev'),idx('test')]for j in range(2)])
    distinct=np.unique(src[:48])
    tok=[v['ids'][v['start']:v['end']]for v in rows]
    meta=np.array([[v['form'],len(w)]for v,w in zip(rows,tok)],float)
    def edge(i,j):
        a,b=tok[i],tok[j]
        return [float(a==b),float(a[0]==b[0]),float(a[-1]==b[-1]),len(set(a)&set(b))/len(set(a)|set(b)),abs(len(a)-len(b)),sum(x==y for x,y in zip(a,b))/max(len(a),len(b)),sum(x==y for x,y in zip(reversed(a),reversed(b)))/max(len(a),len(b))]
    lexical=np.array([[[edge(i,j) for j in q]for i in q] for q in src])
    def standard(x):
        v=x[:48].reshape(-1,x.shape[-1])
        return np.clip((x-v.mean(0))/np.maximum(v.std(0),1e-6),-4,4).astype('f4')
    def pack(f,q):
        node=np.concatenate([np.repeat(f[:,0:1],6,1),f,q[:,0]],-1)
        con=np.concatenate([np.repeat(node[:,:,None],6,2),np.repeat(node[:,None],6,1),q],-1)
        return standard(node),standard(con)
    out=[pack(meta[src],lexical)]
    for l in [0,8,20,26]:
        arr=p[str(l)].astype(float)
        feats=[meta[src]];links=[lexical]
        for a in arr.transpose(1,0,2):
            lens=np.linalg.norm(a,axis=-1,keepdims=True)
            u=a/lens;z=u-u[distinct].mean(0)
            e,v=np.linalg.eigh(z[distinct]@z[distinct].T)
            P=z[distinct].T@v[:,-4:]/np.sqrt(e[-4:])
            feats.extend([lens[src],(z@P)[src]])
            for b0 in [u,z/np.linalg.norm(z,axis=-1,keepdims=True)]:
                links.append((b0[src]@b0[src].transpose(0,2,1))[...,None])
        out.append(pack(np.concatenate(feats,-1),np.concatenate(links,-1)))
    return out
class Unit(nn.Module):
    def __init__(self,d,h,o):
        super().__init__()
        self.inp=nn.Linear(d,h);self.gate=nn.Linear(d,h);self.U=nn.Linear(h,h,bias=False)
        self.out=nn.Linear(h,o)
    def forward(self,slots,static=False):
        s=0.;acc=[]
        for x in slots:
            v=self.inp(x)
            ref=torch.tanh(v)if static else (s if acc else torch.zeros_like(v))
            f=self.gate(x).sigmoid()
            w=torch.tanh(v+self.U(ref))
            s=f*w+(1-f)*s
            acc.append(w*f)
        return self.out(sum(acc)/len(acc) if static else s)
def delta(x):
    z=x-x[:,0:1,0:1]
    return z-z.mean(-1,keepdim=True)
def center(x):return x-x.mean(1,True)-x.mean(2,True)+x.mean((1,2),True)
def predict(features,y,mode,seed):
    torch.manual_seed(seed)
    rank={'A':0,'B1':1,'B2':2}.get(mode,-1)
    node=rank>=0
    f=[torch.tensor(g[0 if node else 1]).flatten(1,-2) for g in features]
    xx=f[:1]if mode=='lex'else f[1:2] if mode=='emb'else f[:0:-1] if mode=='reverse'else f[1:]
    model=Unit(xx[0].shape[-1],{0:26,1:22,2:18}.get(rank,19),22*(rank+1)if node else 11)
    opt=torch.optim.AdamW(model.parameters(),lr=.008,weight_decay=.02)
    def emit(data):
        z=model(data,mode=='static')
        if not node:return delta(z.reshape(-1,6,6,11))
        a,b=z.view(len(z),6,2,rank+1,11).unbind(2)
        t=a[:,:,None,0]+b[:,None,:,0]
        if rank:t=t+(a[:,:,None,1:]*b[:,None,:,1:]).sum(3)
        return delta(t)
    target=torch.tensor(y,dtype=torch.float32)
    for step in range(110):
        out=emit([v[:48]for v in xx]);diff=out-target
        loss=diff.square().mean()+center(diff).square().mean()
        opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():pred=emit([v[48:]for v in xx]).numpy().astype(float)
    return pred,sum(t.numel()for t in model.parameters()),float(loss.detach())
def limit(z,rank):
    # Truncate only the predicted interaction. No intervention data from the held families.
    v=dc(z);u,s,w=np.linalg.svd(v.transpose(0,3,1,2),full_matrices=False)
    s[:,:,rank:]=0
    return z-v+((u*s[:,:,None,:])@w).transpose(0,2,3,1)
def seal():
    guard();d=verify92('dev1');need(not (D/'seal.json').exists(),'sealed')
    torch.set_num_threads(2)
    mat,base,_,_=tables('dev')
    y=cent(mat-base[:,None,None])
    feats=features(d);out={'zero':np.zeros_like(y),'role':np.tile(y.reshape(24,2,6,6,11).mean(0),(24,1,1,1))}
    stats={}
    for mode in ['lex','emb','A','B1','B2','static','reverse','C']:
        a,p,l=zip(*[predict(feats,y,mode,s)for s in [4592,4593,4594]])
        z=np.mean(a,0)
        if mode in ('B1','B2'):z=limit(z,int(mode[-1]))
        out[mode]=z-z[:,0:1,0:1]
        stats[mode]=dict(parameters=p[0],train_loss=l)
        print(clock(),mode,p[0],np.round(l,4),flush=True)
    np.savez(D/'pred.npz',**out)
    save(D/'seal.json',dict(time=clock(),code=sha(Path(__file__)),tables=sha(Path(__file__).with_name('p4592_tables.py')),models=sha(D/'models.md'),dev=sha(d/'index.json'),pred=sha(D/'pred.npz'),stats=stats))
    print(sha(D/'seal.json'))
if __name__=='__main__':seal()
