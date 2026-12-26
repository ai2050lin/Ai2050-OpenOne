from p4609_panel import *
import numpy as np
T=P/'p4615';E=P/'p4612'
doc=read(R/'qwen.json');pairs=doc['pairs']
def good(d):
    for k,h in read(d/'done.json').items():assert sha(d/k)==h
    return d
def ci(x,alpha=.05):
    x=np.asarray(x,float)
    z=x[np.random.default_rng(4615).integers(len(x),size=(8000,len(x)))].mean(1)
    return np.array([x.mean(0),*np.quantile(z,[alpha/2,1-alpha/2],axis=0)]).T.tolist()
def cs(x,y):
    return (x*y).sum(-1)/np.maximum(np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1),1.e-14)
def centers(y):return y-y.mean(-1,keepdims=True)
def pair(a):return (a[...,::2,:]+a[...,1::2,:])/2,(a[...,::2,:]-a[...,1::2,:])/2
def margin(x,subset):
    z=np.array([p['new']for p in subset]); to=np.eye(11)[z].reshape(len(z),*([1]*(x.ndim-2)),11)
    return (x*to).sum(-1)-np.where(to,-np.inf,x).max(-1)
def build():
    d=good(T/'causal1')
    design=read(d/'design.json')
    names=design['arms'];scores=np.load(d/'scores.npy').astype(float)
    label=np.array([p['gold']for p in pairs])
    ok=(scores[0].argmax(-1)==label[:,None]).all((0,2))
    delta=centers(scores-scores[:1])
    c,diff=pair(delta)
    loss=(delta**2).mean(-1)
    fam=loss.mean((1,3))
    flip=(scores.argmax(-1)!=scores[0].argmax(-1))
    mask=np.arange(32)>=12
    out={'ok':ok.tolist(),'n':int(ok[mask].sum()),'fit':{}}
    for tag,use in [('held',mask),('pass',mask&ok)]:
        z=dict(n=int(use.sum()),effects={},tests={})
        for i,name in enumerate(names):
            def view(k):
                a=k[i][:,use]
                return dict(cos=ci(cs(a[...,0,:],a[...,1,:]).mean(0)),cross=ci(cs(a[0,:,:,None],a[1,:,None]).mean((1,2))),
                    same=ci(cs(a[0],a[1]).mean(1)),alias=ci(cs(a[0],a[1,:,::-1]).mean(1)),energy=float((a**2).mean()))
            z['effects'][name]=dict(mse=ci(fam[i,use]),byForm=loss[i][:,use].reshape(2,-1,2,2).mean((0,1,3)).tolist(),flips=int(flip[i][:,use].sum()),common=view(c),diff=view(diff))
        for a,b in [('M','Ma'),('M','Mr'),('H','Ha'),('H','Hr'),('Me','Mae'),('He','Hae'),('M','MfixH'),('MfixHa','MfixH'),('M','MfixAll'),('noRoute','onlyH'),('onlyHa','onlyH'),('MfixHr','MfixH')]:
            i,j=names.index(a),names.index(b)
            gap=(fam[i]-fam[j])[use]
            z['tests'][a+'-'+b]=dict(gap=ci(gap,.0125 if a in ['M','H']and b in ['Ma','Ha','Mr','Hr']else .05),
              wins=int((gap>0).sum()),forms=ci((loss[i]-loss[j])[:,use].reshape(2,-1,2,2).mean((0,3))))
        out['fit'][tag]=z
    eligible=mask&np.array(design['match']).reshape(2,32,2)[0,:,0]
    out['ablation']={'n':int(eligible.sum()),'arms':{name:ci(loss[i][:,eligible,:2].mean((0,2)))for i,name in enumerate(names)if i in [18,19,20,21,22]}}
    out['ablation']['diff_vs_active']=ci((loss[18]-loss[19])[:,eligible,:2].mean((0,2)))
    write(T/'causal.json',out)
    print('N',out['n'],'paired',out['ablation'])
    for n,v in out['fit']['held']['tests'].items():print(n,np.round(v['gap'],6),v['wins'])
    return scores,design,ok
if __name__=='__main__':
    check_write(T,1<<24);build()
