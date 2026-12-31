from p4768_run import *
from p4767_path import score
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
N=1152
class Panel:
    def __init__(self,d,train):
        a=slice(0,N)if train else slice(N,None)
        self.rows=read(R/'rows.json')[a]
        self.x,self.p=runner.inputs(d['seq'][a]);self.n=len(self.rows);self.i=ar(self.n)
        self.mask=gpu([v+[-1]*(s.W-len(v))for v in d['reg'][a]])
        self.features=[];self.trace=[]
    def g(self):return self.x[self.i,self.p]
    def state(self):
        av=(self.mask>=0).float();av[:,0]=0
        self.features.append(np.stack([cpu(self.g()),cpu(self.x[self.i,self.p-1]),cpu((av[:,None]@self.x)[:,0]/self.p[:,None])]))
def normal(b,P,detail=False):
    buf=collections.defaultdict(list);pointer=[0]
    def hook(m,args):
        a=args[0];n=len(a);k=pointer[0];pointer[0]+=n
        buf['all'].append(a[ar(n),P.p[k:k+n]].clone())
    if detail:h=b.mlp.down_proj.register_forward_pre_hook(hook)
    current=P.g();kv=step(b,P.x,s.rot,s.W)
    if detail:h.remove()
    return current,kv,t.cat(buf['all'])if detail else None
def source(b,y,kv,P):
    q=b.self_attn.q_proj(b.input_layernorm(y)).reshape(P.n,32,1,128)
    co,si=(r[0,P.p,None,:]for r in s.rot)
    q=apply_rotary_pos_emb(q,q,co,si)[0].reshape(P.n,8,4,128)
    L=(q@kv[0].transpose(-1,-2))*b.self_attn.scaling
    A=L.masked_fill(P.mask[:,None,None,:]<0,-t.inf).softmax(-1)
    pieces=t.stack([((A*(P.mask[:,None,None,:]==r))@kv[1]).reshape(P.n,32,128) for r in range(4)],2)
    return pieces,A.reshape(P.n,32,s.W)
def diff_index(P):
    peers={}
    for i,v in enumerate(P.rows):
        key=tuple([v[q]for q in ('lang','task','style','frame')]+[int(P.p[i])])
        peers.setdefault(key,[]).append(i)
    pairs=[(i,j)for grp in peers.values()for i,j in zip(grp[::2],grp[1::2])]
    return np.array(pairs).T
def measure(P,kv,b,v,pairs):
    pieces,A=source(b,v,kv,P)
    i,j=pairs;W=b.self_attn.o_proj.weight.T.reshape(32,128,-1)
    gram=W@W.transpose(1,2)
    def norm(x):return t.einsum('nhi,hij,nhj->nh',x,gram,x).clamp_min(0).sqrt().mean(0)
    terms=[norm(pieces[i,:,0]-pieces[j,:,0]),norm(pieces[::2,:,2]-pieces[1::2,:,2]),norm(pieces.sum(2))]
    for r in range(4):
        terms.append(norm(pieces[:,:,r]));terms.append((A*(P.mask[:,None]==r)).sum(2).mean(0))
    return cpu(t.stack(terms))
def pick(heads,groups):
    record={}
    for k,key in enumerate(['object','format']):
        rank=heads[:,k].copy()
        if k:rank[record['object'][0],record['object'][1]]=0
        j,h=map(int,np.unravel_index(rank.argmax(),rank.shape));a=heads[j,2]
        candidates=[i for i in np.argsort(abs(a-a[h]))if i!=h]
        record[key]=[j,h,int(candidates[0])]
    sets=[]
    for j,m in enumerate(groups,25):
        o=np.argsort(-m[0])[:8].tolist()
        f=[int(i)for i in np.argsort(-m[1])if i not in o][:8]
        used=set(o+f);ctrl=[]
        for i in o+f:
            q=next(int(c)for c in np.argsort(abs(m[2]-m[2,i]))if c not in used)
            used.add(q);ctrl.append(q)
        sets.append((float(m[0,o].sum()+m[1,f].sum()),j,o,f,ctrl))
    _,j,o,f,ctrl=max(sets)
    record.update(layer=j,objects=o,formats=f,ctrl=ctrl)
    return record
def discover(d):
    P=Panel(d,True);pairs=diff_index(P);I,J=pairs
    heads=[];groups=[]
    for j in range(32):
        if j in (0,8,14):P.state()
        with s.layers(j)as(b,):
            v,kv,z=normal(b,P,j>=25)
            if j<25:heads.append(measure(P,kv,b,v,pairs))
            elif j<30:
                norm=b.mlp.down_proj.weight.norm(dim=0)
                g=t.stack([(z[I]-z[J]).abs().mean(0),(z[::2]-z[1::2]).abs().mean(0),z.abs().mean(0)])*norm
                groups.append(cpu(g))
            elif j==31:targets=cpu(z[:,UNITS])
            del kv
        s.log('discovery B'+str(j),int(25*(j+1)/32))
    result=score(P.g(),s.load('lm_head.weight'))
    heads=np.stack(heads);groups=np.stack(groups);plan=pick(heads,groups)
    np.savez(s.out/'train.npz',heads=heads,groups=groups,pairs=pairs,z=targets,**result)
    write(s.out/'lock.json',dict(selection=plan,at=time.strftime('%F %T'),source=sha(s.out/'train.npz')))
    s.log('lock '+str(plan),26)
    return P.features,result,targets,plan
def forecast(P,design,result,targets):
    teach=np.c_[targets,result['gap'],result['sp']]
    pred=[];near=[]
    for d,w in zip(design,P.features):
        k=0
        for x,y in zip(d,w):
            f=np.concatenate((x,y));f-=x.mean(0)
            f/=np.maximum(np.linalg.norm(f,axis=1,keepdims=True),1e-7)
            k=k+(f@f[:N].T)/3
        m=teach.mean(0)
        pred.append(m+k[N:]@np.linalg.solve(k[:N].astype(float)+.12*np.eye(N),teach-m));near.append(k[N:].argmax(1))
    np.savez(s.out/'prediction.npz',pred=pred,near=near)
    write(s.out/'forecast.json',dict(at=time.strftime('%F %T'),sha=sha(s.out/'prediction.npz')))
