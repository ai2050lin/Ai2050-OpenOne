"""Retrospective only: follow the final two natural colors through the native residuals."""
from p4742_score import *
def measure(tag):
    d=R/tag;doc=read(R/f'{tag}.json');end=doc['model']['blocks']
    raw=np.load(d/'scores.npz')['logits'][0].astype(float);q=np.load(d/'suffix.npz')['lens'].astype(float)
    depths=np.r_[0,8,np.arange(14,end+1)]
    n=len(raw);i=np.arange(n);second,first=np.argsort(raw)[:,-2:].T
    gap=q[:,i,first]-q[:,i,second]
    final=margin(raw);norm=np.linalg.norm(center(q),axis=2)
    r=gap/np.maximum(norm,1e-10)
    win=(q.argmax(2)==first)
    top=(q.argsort(2)[:,:,-2:]==np.stack([second,first],axis=1)).all(-1)
    out={}
    for name,test in [('all',i>=0),('daily',i<1536),('plant',i>=1536),('weak',final<=.5),('strong',final>.5)]:
        def info(k):
            g=gap[k];mag=abs(g-final)
            return dict(win=int(win[k,test].sum()),exact2=int(top[k,test].sum()),positive=int((g[test]>0).sum()),
                        reversal=int((win[k,test]&(~win[k+1:,test]).any(0)).sum()),
                        medianSigned=np.median(g[test]),angle=np.median(r[k,test]),norm=np.median(norm[k,test]),
                        mae=mag[test].mean())
        out[name]=dict(n=int(test.sum()),stages={str(k):info(j)for j,k in enumerate(depths)})
    write(R/f'{tag}_margin.json',out)
    print(tag,[(k,v['win'],v['positive'],v['reversal'],round(v['medianSigned'],2))for k,v in out['all']['stages'].items()if int(k)in [14,20,end-6,end-5,end-1,end]])
if __name__=='__main__':
    for tag in MODELS:measure(tag)
