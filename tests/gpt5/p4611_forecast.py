"""P4611. Freeze downstream predictions from a pass ending at hs8."""
from p4611_base import *
def batch():
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'))
    prompts=['Index\nEntry\n','Entry\nIndex\n','Record\nIndex\n']
    rows=[]
    for p in prompts:
        head=tok.encode(p).ids
        assert len(head)==4
        for i in range(32):
            for j in [0,6]:
                r=s.doc['rows'][i*16+j]
                assert tok.encode(p+r['text']).ids==head+r['ids']
                rows.append(dict(r,text=p+r['text'],ids=head+r['ids'],start=r['start']+4,end=r['end']+4))
    return rows
def extract(x,rr):
    return t.stack([s.pool(x,s.span(rr)),x[t.arange(len(x)),[r['end']-1 for r in rr]],x[t.arange(len(x)),[len(r['ids'])-1 for r in rr]]],1).cpu().numpy()
def axes(z):
    # x[pair,receiver,teacher]
    a=z[:,[0,1],[0,1]]
    b=z[:,[1,0],[0,1]]
    return np.stack([(a+b)*.5,(a-b)*.5],-1)
def targets(n,k):
    u=axes(n)
    return np.concatenate([u,axes(k)-u],-1)
def features(rr,A,E,F):
    fields=[]
    for i,r in enumerate(rr):
        j=i^1
        def name(a):return a['ids'][a['start']:a['end']]
        a=name(r);b=name(rr[j])
        v=[len(a),len(b),len(r['ids']),len(rr[j]['ids']),float(a[-1]==b[-1]),len(set(a)&set(b))/len(set(a)|set(b))]
        for z in (A,E,F-E):
            x=z[i].astype(float);y=z[j].astype(float)
            n=np.linalg.norm(x,axis=1);m=np.linalg.norm(y,axis=1)
            v+=list(n)+list(m)+list((x*y).sum(1)/np.maximum(n*m,1e-10))
        fields.append(v)
    return np.array(fields)
def freeze(rr,A,E,F):
    doc=read(U/'results.json')
    def y(p):
        return targets(*[np.array(doc[p][k]['effect'])[:24]for k in ['base','ko']])
    x=features(rr,A,E,F)
    train=np.r_[0:48,64:112]
    Y=np.concatenate([y('index'),y('entry')]).reshape(96,4)
    base=Y.mean(0)
    Z=x[train]
    sd=Z.std(0)
    xz=np.clip((x-Z.mean(0))/np.where(sd>1e-7,sd,1),-4,4)
    xz[:,sd<=1e-7]=0
    params=dict(X=x,Y=Y,train=train)
    pred=[np.tile(base,(64,1))]
    for k in (6,15,33):
        w=xz[train,:k]
        C=np.linalg.solve(w.T@w+10*np.eye(k),w.T@(Y-base))
        params[str(k)]=C
        pred.append(xz[-64:,:k]@C+base)
    np.savez(s.out/'prediction.npz',pred=pred,**params)
    write(s.out/'freeze.json',dict(time=time.strftime('%F %T'),train_source=sha(U/'results.json'),pred=sha(s.out/'prediction.npz'),features=sha(s.out/'features.npz'),code=sha(Path(__file__))))
@t.no_grad()
def run():
    assert s.tag=='qwen'
    rr=batch()
    x,_=inputs([r['ids']for r in rr]);A=extract(x,rr)
    for j in range(6):
        s.fwd(x,j);s.log('shallow '+str(j),8+10*j)
    with s.layers(6) as L:
        a=[];b=[]
        for h in x.split(16):
            y,u=s.tapped(L[0],h)
            z=y.clone()
            z[:,0]-=u[:,0,6972,None]*L[0].mlp.down_proj.weight[:,6972]
            a.append(y);b.append(z)
        x=t.cat(a+b)
        del a,b
    np.save(s.out/'h7.npy',x.view(2,len(rr),s.W,s.H)[:,-64:].cpu().numpy())
    s.fwd(x,7)
    E=extract(x[:192],rr);F=extract(x[192:],rr)
    write(s.out/'rows.json',rr)
    np.savez(s.out/'features.npz',x0=A,x8=E,z8=F)
    freeze(rr,A,E,F)
if __name__=='__main__':start(run)
