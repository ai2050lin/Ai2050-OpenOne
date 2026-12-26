from p4627_atlas import *
from p4627_predict import label
def ratio(x,b):
    x=np.array(x);b=np.array(b);assert x.shape==b.shape and x.ndim==1
    if b.mean()<1e-12:return None
    r=np.random.default_rng(4627).integers(0,len(x),(5000,len(x)))
    return [float(1-x.mean()/b.mean()),*np.quantile(1-x[r].mean(1)/np.maximum(b[r].mean(1),1e-14),[.025,.975]).tolist()]
def avg(x):return x.reshape(len(x),-1).mean(1)
def contrast(y,k):
    cols=slice(11,13) if k==2 else slice(0,11)
    a=y.reshape(len(y),-1,2,2,3,2,13)[:,:,:,:,k,:,cols]
    u=a[...,0,:]-a[...,1,:]
    return u-u.mean(-1,keepdims=True)
def score(src):
    folder=verify27(src)
    y=np.load(folder/'y.npy').astype(float)
    results={}
    for k,attr in enumerate(['flower','leaf','order']):
        x=contrast(y,k)
        # arm, group, form, pre, score
        sq=(x-x[0])**2
        d=sq.mean(-1)
        def at(i):return avg(d[i])
        def wcost(r):
            return .5*sum(avg(((x[r+e+2]-x[r+e])**2))for e in [0,1])
        n=avg(x[0]**2);base=at(3)
        primary=ci(wcost(4)-wcost(0),.05/3)
        def tab(mask):
            return dict(absolute=ci(at(mask)),rms=float((at(mask).mean()/n.mean())**.5),post_pre=[float(np.sqrt(d[mask,:,:,j].mean()/n.mean()))for j in range(2)],power=float(np.sqrt(np.mean(x[mask]**2)/n.mean())))
        def inter(bits):
            parts=[sum([b for j,b in enumerate(bits)if m>>j&1])for m in range(2**len(bits))]
            v=sum(x[i]*(-1)**(len(bits)-i.bit_count()) for i in parts)
            return dict(rms=float(np.sqrt(np.mean(v*v)/n.mean())),project=ci(avg(v*x[0])/n.mean()))
        alt={key:dict(full=ratio(at(i),base),per_name=[ratio(d[i,:,j].mean(-1),d[3,:,j].mean(-1)) for j in range(2)])for i,key in enumerate(['self','alias','reverse','foreign','random'],16)}
        results[attr]=dict(variance=ci(n),masks=[tab(m)for m in range(16)],lossW=[ci(wcost(r))for r in (0,4)],Wdiff=primary,interaction={k:inter(bits)for k,bits in zip(['EW','ER','WR','EWR'],[[1,2],[1,4],[2,4],[1,2,4]])},rescue=alt,
            alias_win=[ci(at(m)-at(17),.05/3)for m in (18,19,20)],removeI=tab(21),
            I_change=ci(d[21,:,:,1].mean(1)-d[21,:,:,0].mean(1)),
            r_vs_natural=ci(at(4)-at(3)),fullcut_max=float(abs(x[15]).max()))
        assert abs(x[15]).max()<.002
    if src.startswith('test'):
        pred=np.load(U/'forecast.npz')
        y0=label(y).T.reshape(-1,2,2,3,8)
        scores={}
        for key0 in pred.files:
            m=pred[key0]
            scores[key0]={}
            for f0,x0 in [('same',m),('alias',m[:,::-1])]:
                e=(x0-y0)**2;b=y0**2
                scores[key0][f0]=dict(net=ratio(avg(e),avg(b)),byName=[ratio(avg(e[:,i]),avg(b[:,i]))for i in range(2)],attrs=[ratio(avg(e[:,:,:,i]),avg(b[:,:,:,i]))for i in range(3)],perMask=[ratio(avg(e[...,i]),avg(b[...,i]))for i in range(1,8)])
        results['forecast']=scores
    print(src,{k:(results[k]['Wdiff'],results[k]['alias_win'][0])for k in ['flower','leaf','order']})
    write(U/(src+'-effects.json'),results)
def supp():
    f=verify27('matched1')
    data=np.load(f/'check.npz')
    z=data['delta']
    norm=lambda v:np.linalg.norm(v,axis=-1)
    a,b,c,d=z.transpose(3,0,1,2,4)
    ab=a-b;cd=c-d
    between=(norm(ab)+norm(cd))*.5
    within=(norm(a-c)+norm(b-d))*.5
    sim=angle(ab,cd)
    share=data['share']
    prob=data['route'].reshape(40,38,2,2,4,2,2,-1)
    # layer, group, name, gap, word, plant, path, head
    p=prob.mean((2,4,5,7))
    out=dict(over=ci(avg(between-within)),cross=ci(avg(between)),within=ci(avg(within)),alignment=ci(avg(sim)),near_far=ci((between[:,:,1]-between[:,:,0]).mean(1)),near_far_cos=ci(avg(angle(ab[:,:,0],ab[:,:,1]))),
        shares=share.mean((2,3,4)).tolist(),mlp=ci(avg(share[:,1].sum(0))),attention=p.mean(1).tolist(),mass=p[8:14].mean((0,1)).tolist())
    write(U/'matched.json',out)
def sensitivity():
    f=verify27('grad1')
    a=read(f/'audit.json')
    summary={}
    for key,b in a['data'].items():
        v=np.array(b['mse']).mean((1,2,3,4))
        base=np.array(b['truth'])[0].mean()
        summary[key]=np.sqrt(v/base).tolist()
    write(U/'grad.json',summary)
if __name__=='__main__':
    for stage in sys.argv[1:]:
        if stage=='matched':supp()
        elif stage=='grad':sensitivity()
        else:score(stage)
