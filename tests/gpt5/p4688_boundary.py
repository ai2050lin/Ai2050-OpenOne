"""Post-hoc error localization. Oracle inputs are never labelled as early forecasts."""
from p4688_metrics import *
def analyze(tag):
    d=B/tag[0]
    pred=np.load(d/'forecast.npz')['14']
    z=dict(np.load(d/'arms.npz'))
    y=truth(d)
    ii=np.flatnonzero(np.arange(len(y))%12//2==2)
    y0=y[ii,2]
    g=y[ii,1]
    p0=pred[ii,2]
    pg=pred[ii,1]
    small=sum(y[ii,k] for k in [7,8,9,10])
    out={}
    for key,step in [('low',-.1),('high',.1),('zero',-1)]:
        actual=center(z[key][ii])
        change=winner(actual)!=winner(y0)
        result={}
        for name,p in dict(initial=y0,early=p0+step*pg,oracleGain=p0+step*g,oracleStart=y0+step*pg,
                oracleBoth=y0+step*g,bands=y0+step*small).items():
            hit=winner(p)==winner(actual)
            result[name]=dict(hit=int(hit.sum()),flips=int(sum(hit&change)),false=int(sum(~change&~hit)),
                rmse=float(np.mean((actual-p)**2)**.5))
        out[key]=dict(cases=len(ii),flip=int(change.sum()),table=result)
    status={}
    values=[('W',0),('G',1),('Y',2),('dG',4)]
    for name,j in values:
        actual=y[ii,j]
        err=pred[ii,j]-actual
        e=np.mean(err**2)
        frame=(err[::2].mean(0)**2+err[1::2].mean(0)**2).mean()/2
        resid=(demean(err)**2).mean()
        assert abs(e-resid-frame)<1e-9
        status[name]=dict(totalRMSE=e**.5,frameRMSE=frame**.5,individualRMSE=resid**.5,frameShare=frame/e)
    out['status']=status
    out['bandResidualRatio']=float(np.linalg.norm(g-small)/np.linalg.norm(g))
    out['largeResidualRatio']=float(np.linalg.norm(center(z['zero'][ii])-y0+g)/np.linalg.norm(center(z['zero'][ii])-y0))
    write(B/f'{tag}_diagnostic.json',out)
    print(tag,[{k:v['hit']for k,v in out[label]['table'].items()}for label in ['low','high','zero']],out['bandResidualRatio'],out['largeResidualRatio'])
if __name__=='__main__':
    for tag in sys.argv[1:]or models:analyze(tag)
