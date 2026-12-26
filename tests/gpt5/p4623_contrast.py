"""Paired family contrasts for direction changes and the alias interaction."""
from p4623_score import *
def main():
    check_write(V,1<<23)
    a=np.load(V/'actual.npz')
    v=panel()
    f=np.load(checked23('predict1')/'forecast.npz')
    core=np.load(checked23('core1')/'out.npz')
    el=(core['base'][:,0,12:20,:11].argmax(-1)==np.array([u['gold']for u in v])[:,None]).all(1)
    report={}
    for key in ['micro','q13','q14']:
        x=a[key];s=x[...,0];r=x[...,1]
        flag=s>abs(r)
        d=a[key+'_gain']
        real=np.stack([d[:,:,:,0,2]-d[:,:,:,0,3],d[:,:,:,1,3]-d[:,:,:,1,2]],-1)
        assert abs(real-real[:,:,:1]-np.stack([s+r,s-r],-1)).max()<.0001
        y=report[key]={}
        for m,mode in enumerate(methods):
            data=y[mode]={}
            for i,j,k in [(3,1,'refreshMinusFrozen'),(1,2,'correctMinusSwap')]:
                diff=flag[:,m,i].astype(float)-flag[:,m,j]
                data[k]=dict(S=ci23(s[:,m,i]-s[:,m,j]),R=ci23(r[:,m,i]-r[:,m,j]),both=ci23(diff),gain=count(diff>0),loss=count(diff<0),
                    eligible=ci23(diff[el]),absolute=ci23(real[:,m,i].min(-1)-real[:,m,j].min(-1)))
            if key=='q14':
                pred=srpair(f['pred'][0,:,m,3])
                g=pred[:,0]>abs(pred[:,1]);delta=s[:,m,3]-abs(r[:,m,3])
                data['eligibleForecast']=dict(n=count(el),actual=count((delta>0)&el),expected=count(g&el),joint=count(g&el&(delta>0)))
                for lab,obs,hat in [('s',s[:,m,3],pred[:,0]),('r',r[:,m,3],pred[:,1])]:
                    data[lab+'Eligible']=dict(rms=float(np.sqrt(np.mean((obs-hat)[el]**2))),zero=float(np.sqrt(np.mean(obs[el]**2))))
    write(V/'contrasts.json',report)
    print(report['q14']['guard'])
if __name__=='__main__':main()
