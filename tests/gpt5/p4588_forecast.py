"""Train outside each test family. Predict all colors before extracting paired contrasts."""
from p4588_stats import *
def gram(x):
    x=x.astype('f8')
    x/=np.maximum(np.linalg.norm(x,axis=1)[:,None],1.e-12)
    return x@x.T
def kernelsets():
    p=A/'input.npz';check(p,jsonread(HOME/'final.json')['files'][p.relative_to(ROOT).as_posix()])
    d=np.load(p)
    words=[' '+z.lower()+' 'for item in plants for z in item['names']]
    last=np.array([z[-1]for item in plants for z in item['token']])
    lex=defaultdict(lambda:len(lex))
    tri=np.zeros((len(words),sum(map(len,words))),dtype='f4')
    for i,x in enumerate(words):
        for j in range(len(x)-2):tri[i,lex[x[j:j+3]]]+=1
    pos=length[::2]*2+np.arange(2*N)%2
    for k,x in [('position',(pos[:,None]==pos).astype(float)),('last',(last[:,None]==last).astype(float)),('spelling',gram(tri[:,:len(lex)]))]:
        yield k,lambda f,j:x
    for k in ['emb','pred']:
        val=d[k]
        yield k,lambda f,j:gram(val[j::2])
    H=[];Q=[]
    for f in range(2):
        h=(load77(f'h8_{f}.npy')[:,0].astype('u4')<<16).view('f4')
        H.append((h*mask[...,None]).sum(1))
        Q.append((load77(f'query_{f}.npy').astype('u4')<<16).view('f4'))
    for k in ['hs8','query','add','product']:
        def compute(f,j):
            s=gram(H[f][j::2])
            q=(gram(Q[f][j::2,0])+gram(Q[f][j::2,1]))/2
            return dict(hs8=s,query=q,add=(s+q)/2,product=(s+q+s*q)/3)[k]
        yield k,compute
def evaluate(p,t):
    a=p-t
    def calc(p,t):
        err=(p-t)**2
        den=(t*t).mean((1,2))
        gain=den-err.mean((1,2))
        w=np.vstack([np.ones(n)/n,weights])
        ratios=w@gain/(w@den)
        return dict(gain=ci(ratios),absGain=stat(gain),hit=float(np.mean((1+np.sign(p*t))/2)),latin=float(1-err[:,0].mean()/(t[:,0]**2).mean()),alias=float(1-err[:,1].mean()/(t[:,1]**2).mean()))
    return dict(flower=calc(p[:,:,:,0],t[:,:,:,0]),focus=calc(p[:,:,:,0]-p[:,:,:,1],t[:,:,:,0]-t[:,:,:,1]))
def forecast():
    check88()
    s=center11(oldscore())
    targets={'natural':s[:,:,:,:,1,0],'KV':s[:,:,:,:,0,ARMS.index('KV')]-s[:,:,:,:,0,0]}
    t=np.stack(list(targets.values()),-2).reshape(N*2,2,2,22)
    groups=np.repeat(fam,2)
    result={};data={}
    for k,fun in kernelsets():
        pred=np.full((2,*t.shape),np.nan)
        for j in range(2):
            for f in range(2):
                g=fun(f,j)
                for field in ff:
                    tr=np.flatnonzero(groups!=field);te=np.flatnonzero(groups==field)
                    rhs=t[tr,:,j].reshape(len(tr),44)
                    fit=la.solve(g[np.ix_(tr,tr)]+np.eye(len(tr)),rhs-rhs.mean(0),assume_a='pos')
                    pred[:,te,f,j]=(g[np.ix_(te,tr)]@fit+rhs.mean(0)).reshape(len(te),2,22)[:,[f,1-f]].transpose(1,0,2)
        result[k]={}
        for l,how in enumerate(['same','swap']):
            part=result[k][how]={}
            for m,(name,z) in enumerate(targets.items()):
                truth=dec(z)[2]
                ans=dec(pred[l].reshape(N,2,2,2,2,11)[:,:,:,:,m])[2]
                need(np.isfinite(ans).all(),'finite')
                part[name]=evaluate(ans,truth)
                data[k+'_'+how+'_'+name]=ans;data['truth_'+name]=truth
        print(clock(),k,np.round([result[k][how][name][item]['gain'][0] for how in result[k] for name in targets for item in ['flower','focus']],3),flush=True)
    np.savez(D/'forecast.npz',**data);save(D/'forecast.json',result)
if __name__=='__main__':
    with threadpool_limits(limits=4):forecast()
