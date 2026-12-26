from p4645_base import *
from p4642_score import centre,cos,ci0
def sq(x):return (x*x).sum(-1)
def dot(x,y):return (x*y).sum(-1)
def ratio(f,x,y,alpha=.05):
    if not len(x):return None
    if len(set(f))<2:return [float(np.mean(x)/np.maximum(np.mean(y),1e-20)),None,None]
    return interval(cluster(f,x),cluster(f,y),alpha)
def decomp(y):
    out=y.copy()
    for bit in [1,2,4]:
        for j in range(8):
            if j&bit:out[:,j]-=out[:,j^bit]
    return out
def estimate(y,f):
    b=y[:,0];delta=b[np.arange(len(b))^1]-b
    dv=y-b[:,None];df=decomp(y)
    sq0=sq(delta)
    gain=[ratio(f,sq0-sq(delta-u),sq0)for u in dv.transpose(1,0,2)]
    power=[ratio(f,sq(v),sq(dv[:,7])) for v in df[:,1:].transpose(1,0,2)]
    proj=[ratio(f,dot(d,delta),sq0)for d in df[:,1:].transpose(1,0,2)]
    sing=df[:,[1,2,4]].sum(1);union=dv[:,7]
    add=ratio(f,sq(union)-sq(union-sing),sq(union))
    flips=(y.argmax(2)!=b.argmax(1)[:,None]);other=b.argmax(1)[np.arange(len(b))^1]
    return dict(gain=gain,power=power,proj=proj,add=add,flip=flips.sum(0).tolist(),follow=(flips&(y.argmax(2)==other[:,None])).sum(0).tolist(),
       changes=float(np.sqrt(cluster(f,sq0).mean()/5)),rms=np.sqrt(cluster(f,sq(dv)).mean(0)/5).tolist(),
       direction=[ci0(f,cos(v,delta))for v in dv[:,1:].transpose(1,0,2)])
def test(tag):
    check_write(Y,1<<25)
    p=verified45(tag[0]+'map1')
    lock=read(p/'lock.json');other=read(p/'opened.json')
    assert lock['time']<other['time'] and sha(p/'lock.json')==other['lock']
    for k,v in [('index.npz','index'),('predictions.npz','hash'),('fit.npy','fit')]:
        assert sha(p/k)==lock[v]
    doc=read(Y/'panel.json');rows=doc['rows'];a=np.load(p/'index.npz')
    tr,te=a['train'],a['test'];pairs=a['pairs'][te];i,j=pairs.T
    f=np.array([rows[k]['family']for k in i]);g=np.array([rows[k]['gold']for k in i])
    assert (i[::2]==j[1::2]).all() and (j[::2]==i[1::2]).all()
    train=np.load(p/'fit.npy')[:,:8].astype(float);y=centre(np.load(p/'test.npy')[:,:8].astype(float))
    alias=dict(zip(a['alias'],np.load(p/'alias.npy').argmax(1)))
    reverse=np.arange(len(i))^1
    b=y[:,0];b0=b.argmax(1);good=b0==g;ok=good&good[reverse]
    dual=good&np.array([alias.get(k,-1)==c for k,c in zip(i,g)])
    same=g==g[reverse];changed=b0!=b0[reverse]
    q=f==f
    groups=dict(all=q,same=same,different=~same,eligible=ok&~same,protect=ok&same,dual=dual&dual[reverse]&~same,dualSame=dual&dual[reverse]&same,disagree=changed,outside=np.array([rows[k]['outside'] for k in i]))
    report={}
    for k,take in groups.items():
        fg=f[take]
        assert (take==take[reverse]).all()
        row=dict(n=int(take.sum()//2),families=len(set(fg)),species=len(set(i[take].tolist())))
        if take.any():row.update(estimate(y[take],fg))
        report[k]=row
    target=y[:,7]-b;delta=b[reverse]-b
    pred=np.load(p/'predictions.npz')
    scale=.333 if tag=='qwen'else .436
    models={};loss={}
    for key in pred.files:
        c=pred[key][te]
        v=c[:,0];d=c[:,7]
        gap=v[reverse]-v
        flip=y[:,7].argmax(1)!=b0;est=(v+d).argmax(1)
        initial=v.argmax(1);chg=est!=initial
        top=np.argsort(-v,axis=1)[:,:3]
        realTop=np.argsort(-b,axis=1)[:,:3]
        h1=top[:,None,:]==realTop[:,:,None]
        u0,u1=realTop[:,:2].T
        ids=np.arange(len(v));contrast=lambda z:z[ids,u0]-z[ids,u1]
        base=np.broadcast_to(centre(train[:,0]).mean(0),b.shape)
        score=dict(start=int(sum(initial==b0)),end=int(sum(est==y[:,7].argmax(1))),joint=int(sum(flip&(initial==b0)&(est==y[:,7].argmax(1)))),fp=int(sum(~flip&chg)),fpr=float(sum(~flip&chg)/sum(~flip)),given=int(sum(flip&((b+d).argmax(1)==y[:,7].argmax(1)))),top3=int(h1.any(2).sum()),third=int(h1[:,2,:].any(1).sum()),gapRMSE=float(np.sqrt(cluster(f,(contrast(v)-contrast(b))**2).mean())),
         scaled=ratio(f,sq(delta)-sq(delta-scale*gap),sq(delta)),deltaCos=ci34(f,cos(gap,delta)),effectCos=ci34(f,cos(target,d)),
         arms=[ratio(f,sq(t)-sq(t-vv),sq(t))for t,vv in zip((y[:,1:]-b[:,None]).transpose(1,0,2),c[:,1:].transpose(1,0,2))])
        loss[key]=[sq(b-v),sq(delta-gap),sq(target-d)]
        models[key]=score
    for k,v in models.items():
        for name in ['constant','char','h14']:
            v[name]=[ratio(f,l-x,l,.025) for x,l in zip(loss[k],loss[name])]
    gate=all(models['joint'][z][k][1]>0 for z in ['constant','char']for k in (0,1,2))and models['joint']['fpr']<=.05
    mirror=centre(np.load(p/'mirror.npy').astype(float));sel=np.searchsorted(te,a['mirror'])
    assert (a['pairs'][a['mirror']]==pairs[sel]).all()
    yy=y[sel][:,[0,3,4,7]];fg=f[sel]
    ma=mirror-mirror[:,:1];da=yy-yy[:,:1]
    md=mirror[np.arange(len(sel))^1,0]-mirror[:,0]
    comp=dict(n=len(sel)//2,families=len(set(fg)),baseline=ci34(fg,cos(delta[sel],md)),cos=[ci34(fg,cos(ma[:,m],da[:,m]))for m in range(1,4)],gain=[ratio(fg,sq(md)-sq(md-u),sq(md))for u in ma[:,1:].transpose(1,0,2)])
    examples=[]
    for k in range(len(i)):
        if rows[i[k]]['names'][0]=='Vachellia collinsii':
            examples.append(dict(k=k,fromName=rows[i[k]]['names'][0],toName=rows[j[k]]['names'][0],lead=(y[k,:,10]-y[k,:,9]).tolist(),toLead=float(b[k^1,10]-b[k^1,9]),pred=float(pred['h14'][te[k],0,10]-pred['h14'][te[k],0,9])))
    out=dict(groups=report,models=models,passed=bool(gate),mirror=comp,examples=examples,naturalHits=int(sum(good)),eligibleSpecies=len(set(i[good])),learnedBoth=len(set(i[dual])),flips=int(sum(flip)))
    write(Y/(tag+'.json'),out)
    np.savez(Y/(tag+'_items.npz'),i=i,j=j,group=f,good=good,dual=dual,same=same,ok=ok,margin=y)
    print(tag,report['all']['n'],report['eligible']['n'],out['flips'],out['passed'])
if __name__=='__main__':test(sys.argv[1])
