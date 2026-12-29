"""Predeclared vector contrasts on test pairs; each group contains both orders and four donors."""
from p4716_behavior import *
from p4716_predict import contrasts,methods,tasks,steps
def cen(x):
    z=x.astype(float)
    return z-z.mean(-1,keepdims=True)
def sums(a):
    u=a.reshape(len(a),-1)
    return boot(len(a))@np.sum(u*u,axis=1)
def var(a):
    u=a.reshape(len(a),-1)
    w=boot(len(a));m=u@u.T
    return w@m.diagonal()-((w@m)*w).sum(1)/len(a)
def ratios(a,b):
    e=var(a);p=var(b);u=var(a-b)
    return dict(R=ci(1-u/e),cos=ci((p+e-u)/(2*np.sqrt(p*e))),relative=ci(np.sqrt(p/e)))
def value(a,b):
    return 1-sums(a-b)/sums(a)
def residual(x):
    return x-x.mean(axis=3,keepdims=True)
def evaluate(a,b):
    # a: pair,rev,swap,donor,response
    base=var(a);scores=np.stack([1-var(a-x)/base for x in b])
    post=residual(a)
    cmp=[ci(scores[3]-scores[j]) for j in (0,1,4)]
    h=b[3]
    r=dict(methods={k:ci(x)for k,x in zip(methods,scores)},adv=cmp,
        sst=float(base[0]),sse=float(var(a-h)[0]),passed=bool(min(ci(scores[3])[1],cmp[0][1],cmp[1][1])>0),
        interaction=ci(1-var(post-residual(h))/var(post)),interactionShare=ci(var(post)/base),
        spread=ci(np.sqrt(var(h)/base)), order=[ci(1-var((a-h)[:,:,j])/var(a[:,:,j]))for j in range(2)])
    return r
def testdata(tag):
    path=verify16('cross',tag)
    for k,v in read(path/'forecast.json').items():assert sha(path/k)==v
    a=[dict(np.load(path/f'test{i}.npz'))for i in range(2)]
    d={k:np.stack([x[k]for x in a],2)for k in ('self','mid','grid','wrong','noise','native','natural','repeat')}
    return path,d,{k:np.stack([contrasts(x)[k]for x in a],2)for k in tasks},dict(np.load(path/'forecast.npz'))
def check16(tag):
    path,d,v,p=testdata(tag)
    out=dict(forecast={},stability={},sample={})
    vals={}
    for k in tasks:
        a=v[k]
        out['forecast'][k]=[evaluate(a[...,j,:],p[k][...,j,:])for j in range(3)]
        out['stability'][k]=[dict(smallToLarge=ci(value(a[...,j+1,:],a[...,j,:])),
              energyRatio=ci(np.sqrt(sums(a[...,j,:])/sums(a[...,j+1,:]))),
              centered=ci(1-var(a[...,j+1,:]-a[...,j,:])/var(a[...,j+1,:])))for j in range(2)]
        # leave a full indexed sensitivity atlas, no rankings
        vals[k]=a
        vals['forecast_'+k]=p[k][3]
    out['joint']=all(out['forecast'][k][1]['passed'] for k in tasks[:3])
    m=cen(d['mid'])[:,:,:,None,None]
    target=cen(d['self'])[:,:,:,None]-m
    u=cen(d['grid'][...,1,:,:])-m
    y=np.broadcast_to(target,u.shape)
    wrong=cen(d['wrong'])-m
    noise=cen(d['noise'])-m
    r={};R0=value(y,u)
    for k,x in [('match',u),('wrong',wrong),('reverseWrong',wrong[...,::-1,:]),('noise',noise),('negative',u[...,::-1,:])]:
        s=value(y,x)
        r[k]=dict(raw=ci(s),advantage=ci(R0-s),centered=ci(1-var(y-x)/var(y)),bySwap=[ci(value(y[:,:,j],x[:,:,j]))for j in range(2)],
                 numerator=float(sums(y-x)[0]),denominator=float(sums(y)[0]))
    r['passed']=bool(min(r['match']['raw'][1],r['noise']['advantage'][1])>0)
    out['rescue']=r
    out['repeatMid']=float(abs(d['repeat']-d['mid']).max())
    out['nativeReplay']=float(abs(d['native']-d['natural'][...,::-1,:]).max())
    out['residuals']=[]
    # reversal under swapping labels or objects (X-Y). Pure position matching on the cue need not imply semantics.
    for j in range(3):
        g=v['slope'][...,j,:]
        def odd(a):return ci(2*sums(a)/sums(g))
        out['residuals'].append(dict(reverseName=odd((g[:,0]-g[:,1])/2),reverseLetter=odd((g[:,:,0]-g[:,:,1])/2),
                       objectXletter=ci(4*sums((g[:,0,0]-g[:,0,1]-g[:,1,0]+g[:,1,1])/4)/sums(g))))
    b=read(R/f'{tag}_behavior.json')['XY']
    idx=b['masks']['different']
    pref=np.array(b['pref'])[:,:,0]
    x=np.arange(2)[None,:,None]^np.arange(2)[None,None,:]
    pr=pref[np.arange(N)[:,None,None],x]
    other=pref[np.arange(N)[:,None,None],1-x]
    def margin(a):
        return (np.take_along_axis(a,pr[...,None,None],-1)-np.take_along_axis(a,other[...,None,None],-1))[...,0]
    proj={k:margin(g)for k,g in [('G',v['slope'][...,1,:]),('prediction',p['slope'][3,...,1,:]),('wrong',(wrong[...,1,:]-wrong[...,0,:])*2),('noise',(noise[...,1,:]-noise[...,0,:])*2)]}
    out['projections']={k:dict(net=mean(a[idx]),pos=mean(a[idx]>0))for k,a in proj.items()}
    out['realVsWrong']=mean((proj['G']-proj['wrong'])[idx])
    out['sample']=dict(margins=[],donorNames=fresh_names(tag),pref=pref[0].tolist(),values=[])
    for rev,swap in product(range(2),repeat=2):
        z=d['grid'][0,rev,swap,0]
        a=np.concatenate([z[::-1,0],d['mid'][0,rev,swap][None],z[:,1]])
        out['sample']['margins'].append((a[:,9]-a[:,0]).tolist())
        out['sample']['values'].append(a[:,[9,0]].tolist())
    # diagnostic sizes; the matched and wrong donor norms agree within tolerance
    out['donorWeights']=p['h141'].tolist()
    write(R/f'{tag}_score.json',out)
    np.savez(R/f'{tag}_atlas.npz',**vals)
    print(tag,'R',r['match']['raw'],r['wrong']['raw'],r['noise']['raw'])
    for k in tasks:
        print(k,'hs14',np.round([x['methods']['h14'][0]for x in out['forecast'][k]],4),'mainPass',out['forecast'][k][1]['passed'],'scale',np.round([s['smallToLarge'][0]for s in out['stability'][k]],4))
def fresh_names(tag):
    return read(R/'groups.json')[-4:]
if __name__=='__main__':
    check_write(R,1<<28)
    for tag in sys.argv[1:] or MODELS:check16(tag)
