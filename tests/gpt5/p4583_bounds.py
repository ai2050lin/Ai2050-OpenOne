"""Post hoc geometry audit. Oracle targets constrain writable capacity, never used to forecast."""
from p4583_eval import *
@t.inference_mode()
def bounds(p,d):
    t0,_,log=b.entry(d)
    tr=loadpt('basis');u=tr['U'];mu=tr['bias'].sum(0)
    h=t.from_numpy(un(references('h8'))).cuda()
    change=full(DEV/'s12.npy')-h
    need(t.allclose(change.mean(0),mu,atol=1.e-5),'mean')
    # Leading eigenvectors of exact training endpoint covariance, no transfer states in fit.
    change-=mu
    _,e=t.linalg.eigh(change.T@change)
    basis=t.linalg.qr(e[:,-1024:].flip(1).double(),mode='reduced').Q.float()
    need((basis.T@basis-t.eye(1024,device='cuda')).abs().max().item()<1.e-4,'basis')
    log('endpoint',1,4)
    out={}
    pp=jsonread(PA);rr=pp['rows']
    choose=np.array([not z['train'] for z in pp['plants']])
    tags=[('primary',full(TEST/'s12.npy')-full(ENTRY/'h8.npy'),keep[id0]),
          ('transfer',full(CA/'h14.npy')-full(CA/'h8.npy'),choose[np.nonzero(valid(rr))[0]//4])]
    for label,a,mask in tags:
        a=a[t.tensor(mask,device='cuda')];den=sse(a).sum()
        z=a-mu
        def score(b):
            resid=z-(z@b)@b.T
            return float(1-sse(resid).sum()/den)
        scores={'shared':score(u)}
        for n in (128,256,512,1024):scores[str(n)]=score(basis[:,:n])
        out[label]=scores
    log('native check',2,4)
    net=History('cross')
    net.load_state_dict(loadpt('cross_joint'))
    v=t.tensor(valid(rr),device='cuda')
    x=padded((full(CA/'h8.npy')-tr['x0'])@u,v)[None]
    ids=[a['id']for a in pp['plants']]
    example=4*ids.index('ERBR8')
    selected=t.tensor(choose.repeat(4),device='cuda')
    history=[]
    for step in range(12):
        z=F.layer_norm(x[0],(W,))
        q,k=(z@net.qk[step]).chunk(2,-1)
        base=net.prior.softmax(-1)*net.active
        alpha=(net.prior+(q@k.transpose(-1,-2))/32**.5).softmax(-1)*net.active
        allowed=v & selected[:,None] & (t.arange(11,device='cuda')>=2)
        context=alpha[::2]-alpha[1::2]
        last=v.sum(1)-1
        hist=dict(step=step,tv=float((alpha-base).abs().sum(-1)[allowed].mean()/2),
           cueTV=float(context.abs().sum(-1)[allowed[::2]].mean()/2),
           topOlder=float((alpha.argmax(-1)!=t.arange(11,device='cuda')-1)[allowed].float().mean()),
           example=[alpha[i,last[i],:last[i]].tolist()for i in (example,example+1)])
        history.append(hist)
        x=x+tr['sd'][step]*net(x,slice(step,step+1))
    log('learned attention',3,4)
    forecast=(x[0][v]-(full(CA/'h8.npy')-tr['x0'])@u)@u.T+mu
    losses=sse(tags[1][1]-forecast).cpu().numpy()[tags[1][2]]
    ref=np.load(EV/'transfermetric.npz')['h'][:,labels.index('cross_joint')]
    need(np.allclose(losses,ref,rtol=5.e-5,atol=1.e-4),'forecast')
    out.update(learnt=history,count=int(allowed.sum()),sample=pp['plants'][example//4])
    save(d/'bound.json',out)
    log('done',4,4)
if __name__=='__main__':
    p=initial82(sys.argv[-1]);p.update(phase=4583,parent=PRE82)
    p['design']=dict(protocol=sha(R83/'protocol.md'),train=sha(TR/'index.json'),causal=sha(CA/'index.json'),evaluation=sha(EV/'index.json'),scope='Post hoc energy ceilings, matched cue selection in surrogate. CUDA serial <1h.')
    for z in Path(__file__).parent.glob('p458[23]_*.py'):p['code'][z.name]=sha(z)
    b.gpu.__globals__['D']=R83;b.gpu(p,bounds)
