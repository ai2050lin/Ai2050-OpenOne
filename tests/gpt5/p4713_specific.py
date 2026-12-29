"""Exploratory after Qwen: do gains survive removing each operation's mean?
No endpoint enters the precommitted predictions. Oracle-centering used solely for diagnosis."""
from p4713_score import *
def per(tag):
    z=read(R/f'{tag}_summary.json')
    y=np.array(z['actual'])[:,:6];result={}
    def center(a):return a-a.mean(0)
    def summary(x,y):
        x,y=center(x),center(y)
        xx=np.sum(x*x);yy=np.sum(y*y)
        return dict(R=float(1-np.sum((x-y)**2)/yy),
            cos=float(np.sum(x*y)/np.sqrt(xx*yy))if xx>1e-18 else None,
            norm=float(np.sqrt(xx/yy)))
    def calc(x,y):
        a=summary(x,y)
        # Resample matched blocks, re-estimate operation means within each bootstrap.
        zz=samples(len(x));u=x[zz];v=y[zz]
        u=u-u.mean(1,keepdims=True);v=v-v.mean(1,keepdims=True)
        vals=1-np.sum((u-v)**2,(1,2))/np.sum(v*v,(1,2))
        a['ci']=np.quantile(vals,[.025,.975]).tolist()
        return a
    for k,v in z['pred'].items():
        x=np.array(v)[:,:6]
        result[k]=dict(within=calc(x,y),joint=calc(x[:,3:4],y[:,3:4]),
                       mean_abs_error=np.mean(abs(x-y),0).tolist(),bias=np.mean(x-y,0).tolist())
    result['operations']=y.mean(0).tolist()
    result['optimal']=ci(y.max(-1))
    result['same']=ci(y[:,0])
    best=np.array(z['pred']['secant14'])[:,:6].argmax(-1)
    result['chooseVsSame']=ci(y[np.arange(len(y)),best]-y[:,0])
    result['bestChoice']=np.bincount(best,minlength=6).tolist()
    result['oracle_mean_MAE']=float(abs(center(y)).mean())
    write(R/f'{tag}_specific.json',result)
    print(tag,result['secant14']['within'],result['secant14']['joint'],result['chooseVsSame'])
if __name__=='__main__':
    for tag in sys.argv[1:] or MODELS:per(tag)
