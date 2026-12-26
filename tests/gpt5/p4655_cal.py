from p4653_learn import *
from p4655_panel import B as Z5,O53,O54,train,test
import p4653_screen as screen
def launch(fn):
    screen.Z=Z5
    runjob(fn)
def start():
    rs=init();ds=read(O53/'qualification.json')['dirs']
    pred=Z5/'prediction.json'
    if s.out.name[1]!='1':
        for k,h in read(pred).items():assert sha(ROOT/k)==h
    write(s.out/'phase.json',dict(pred=sha(pred)if pred.exists()else None,code={p.name:sha(p)for p in Path(__file__).parent.glob('p4655_*.py')}))
    return rs,ds
def run():
    rr,ds=start();p=O53/(s.tag[0]+'2b')
    w=np.load(p/'learn.npz');ii=w['ii']
    # previously learned baseline does not require a new pass except two replay controls
    ix=[i*8+k for i in ii for k in train[1:]]+[i*8 for i in ii[:2]]
    rows=[rr[i]for i in ix]
    x,last,im=tensors(rows);mask=s.span(rows)
    bank=[]
    with t.no_grad():
        for k in range(40):
            bank.append(x.clone());s.fwd(x,k,48)
            if k%5==4:s.log('cal fwd B'+str(k),int((k+1)*.9))
    z=s.score(x.requires_grad_(),last)
    g=t.autograd.grad(f(z,t.ones(len(rows),device=C,dtype=t.long)).sum(),x)[0]
    pieces=[]
    for k in reversed(range(40)):
        x=bank.pop()
        with s.layers(k)as (l,):
            for i in range(0,len(x),24):
                a=slice(i,i+24)
                v=x[a].detach().requires_grad_()
                vals=[];hooks=[]
                if k==0:
                    for m in triple(l):hooks.append(m.register_forward_hook(lambda m,h,y:vals.append(y)))
                try:y=s.block(l,v)
                finally:
                    for hh in hooks:hh.remove()
                ds0=t.autograd.grad(y,[v,*vals],g[a])
                g[a]=ds0[0]
                if not k:pieces.append(s.pool(t.cat(ds0[1:],-1),mask[a]))
        if k%4==0:s.log('cal back B'+str(k),36+int((40-k)*1.5))
    D=arr(cat(pieces));Y=arr(z)
    d0=np.concatenate([w[key+'0']for key in 'qkv'],-1)
    err=dict(y=float(abs(Y[-2:]-w['y0'][:2]).max()),D=float(np.linalg.norm(D[-2:]-d0[:2])/np.linalg.norm(d0[:2])))
    write(s.out/'errors.json',err)
    assert max(err.values())<.002,err
    def join(a,b):return np.concatenate([a[:,None],b[:-2].reshape(len(a),5,-1)],1)
    np.savez(s.out/'cal.npz',y=join(w['y0'],Y),D=join(d0,D),ii=ii)
    s.log(str(err),99)
if __name__=='__main__':launch(run)
