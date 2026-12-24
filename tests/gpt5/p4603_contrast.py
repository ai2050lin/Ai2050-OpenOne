"""Exploratory: change of local J when the training pair changes. Fixed receiver derivative."""
from p4603_forecast import *
def main():
    d=valid63('path1');doc=material62();parts=J(np.load(d/'paths.npz')['parts'].astype(float).swapaxes(-1,-2))
    q=np.load(E/'plan.npz')
    truth=J(q['oracle'][...,receivers])
    actual=J(np.load(E/'values.npz')['F'][...,receivers])
    report={}
    for g in [85,98]:
        f=Families(doc['pairs'],g);z={}
        for name,i in [('right_minus_wrong',2),('right_minus_latin',0)]:
            x=parts[1]-parts[i]
            total=truth[1]-truth[i]
            y=actual[1]-actual[i]
            need(abs(x.sum(-1)-total).max()<.001,'replay')
            P0=np.stack([f.f(x[...,k])for k in range(7)],1)
            h=f.f(total);bs=P0[f.bs].mean(1)/h[f.bs].mean(1)[:,None]
            z[name]=dict(local=f.avg(total),observed=f.avg(y),byPath=P0.mean(0).tolist(),meanFraction=(P0.mean(0)/h.mean()).tolist(),
                interval=np.percentile(bs,[2.5,97.5],axis=0).tolist(),
                improve=[f.avg((y-total+x[...,k])**2)-f.avg((y-total)**2) for k in range(7)])
        report[str(g)]=z
    save(E/'contrast.json',report)
    for k,v in report.items():
        for a,j in v.items():print(k,a,round(j['local'],4),np.round(j['meanFraction'],4),np.round(np.array(j['interval'])[:,3],4),np.round(j['improve'][3],5))
if __name__=='__main__':main()
