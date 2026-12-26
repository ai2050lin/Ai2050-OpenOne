from p4633_base import *
from p4632_score import interval
from p4632_facts import ci
def power(y,n):
    return np.square(y).reshape(len(y)//n,-1).mean(-1)
def rms(x,a=.05):return interval(x,np.ones_like(x),a,True)
def score():
    path=valid33('path1');tail=valid33('tail1');joint=valid33('joint1')
    d,pp=panel()
    ix=read(path/'lock.json')['ix']
    assert ix==read(joint/'audit.json')['ix']
    assert sha(path/'pred.npy')==read(path/'lock.json')['pred']
    c=np.load(path/'center.npy',mmap_mode='r')
    pred=np.load(path/'pred.npy',mmap_mode='r')
    old=np.load(B/'early1/n0.npy',mmap_mode='r')[ix,:20]
    ref=np.concatenate([np.load(done32(k)/'scores.npy')for k in ['path1','repeat1']],1)
    yf=np.load(tail/'y.npy')
    yj=np.load(joint/'y.npy')
    assert abs(yf[-1]-ref[-1]).max()<.002 and abs(yj[0]-ref[-1]).max()<.002
    out={}
    for tag,n,sl in [('dual',2,slice(11)),('protect',2,slice(11)),('order',1,slice(11,13)),('type',1,slice(13,15)),('sci',1,slice(11)),('common',1,slice(11))]:
        j=[i for i,p in enumerate(pp)if p['panel']==tag or (p['panel']=='dual'and tag in ['sci','common'] and p['form']==int(tag=='common'))]
        idx=np.array(j)*2;pos=np.arange(20)[None,:]
        mask=(pos>=9)&(pos<np.array([pp[i]['n'] for i in j])[:,None])
        def delta(y):
            v=y[:,idx,sl].astype(float)-y[:,idx+1,sl]
            return v-v.mean(-1,keepdims=True)
        def pw(v):return power(v,n)
        def square(z):return np.array([pw(v[mask].reshape(len(j),-1))for v in z])
        def mag(v):
            return (v*v*mask[...,None]).sum((1,2),dtype=float).reshape(-1,n).mean(1)
        u=delta(yf);v=delta(ref);h=delta(yj)
        prev=pw(v[1]-v[2])
        res={}
        af=(old[idx]+old[idx+1])*.5;df=(old[idx]-old[idx+1])*.5
        for k,arm in enumerate(read(path/'lock.json')['arms']):
            pc=(pred[k,idx]+pred[k,idx+1])*.5;pd=(pred[k,idx]-pred[k,idx+1])*.5
            er=pw(u[k]-u[-1])
            res[arm]=dict(C=interval(mag(af-c[j])-mag(af-pc),mag(af-c[j])),D=interval(mag(df)-mag(df-pd),mag(df)),rms=rms(er),gain=interval(prev-er,prev,.05/3),wins=int(sum(prev>er)))
        a=h[0]-h[1]-h[2]+h[3];b=h[0]-h[4]-h[5]+h[6]
        joint0=dict(rms=[rms(pw(z-h[0]))for z in h],interaction=rms(pw(a),.05/3),sham=rms(pw(b)),adv=ci(pw(a)-pw(b),.05/3),positive=int(sum(pw(a)>pw(b))),GgivenR=rms(pw(h[3]-h[2])),RgivenG=rms(pw(h[3]-h[1])))
        out[tag]=dict(path=res,joint=joint0)
        print(tag,np.round([r['rms'][0]for r in res.values()],4),np.round(res['GL3']['gain'],4),np.round(joint0['adv'],5))
    write(E/'summary.json',out)
def ach():
    out={}
    for tag in ['ach1','transfer1']:
        f=valid33(tag);names=read(f/'audit.json')['arms']
        y=np.load(f/'y.npy')[:,:,:11].astype(float).reshape(len(names),5,6,2,11)
        c=y[...,10]-y[...,9];s0=.5*(c[...,0]-c[...,1])
        result={}
        for i,k in enumerate(names):
            r={}
            for j in range(5):
                if tag=='transfer1' and ((i==7 and j==4)or(i>=8 and j not in [1,4])):continue
                e=y[i,j]-y[0,j];e-=e.mean(-1,keepdims=True)
                r[j]=dict(S=float(s0[i,j].mean()),S_each=s0[i,j].tolist(),both=int((y[i,j].argmax(-1)==[10,9]).all(-1).sum()),colors=y[i,j].argmax(-1).tolist(),margins=c[i,j].mean(0).tolist(),rms=float(np.sqrt(np.mean(e**2))))
            result[k]=r
        out[tag]=result
    write(E/'ach.json',out)
if __name__=='__main__':
    check_write(E,1<<30);score()
    if (E/'transfer1/done.json').exists():ach()