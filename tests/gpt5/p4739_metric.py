"""P4739 exploratory: split perturbation readout into scale along TRAINING mean and perpendicular motion."""
from p4739_score import *
def metric(tag):
    d=R/tag;rows=read(R/f'{tag}.json')['rows'];names=read(d/'arms.json')
    f=np.load(d/'early.npz');w=np.load(d/'slope.npz');s=np.load(d/'scores.npz');tr=load0=np.load(d/'train.npz')['Y'][:,3:14]
    L=dict(zip(names,center(s['logits'].astype(float))));win={k:h.argmax(-1)for k,h in L.items()}
    gold=np.array([r['gold']for r in rows]);margin=np.diff(np.sort(L['J'])[:,-2:],axis=-1).ravel()
    modes=slope(w['modes'].astype(float),float(w['half']));S=modes[0]
    avg=tr.mean(0);u=avg/np.linalg.norm(avg)
    obj=np.arange(len(rows))<768
    metrics={}
    for label,q in dict(object=obj,low=obj&(margin>0)&(margin<=.5),flower=~obj).items():
        if not q.any():continue
        y=S[q];scale=y@u;perp=y-scale[:,None]*u
        def stats(V):
            a=V@u;b=V-a[:,None]*u
            return dict(cos=float(np.mean((V*y).sum(1)/np.maximum(1e-20,np.sqrt(ss(V)*ss(y))))),gain=gain(scale-avg@u,a-avg@u),
                 perpendicular=gain(perp,b),mse=float(ss(y-V).mean()))
        t1={k:stats(f['p'+k][q,3:14])for k in ['0','8','14']}
        allvar=float(ss(y-avg).sum())
        template=[]
        for i in [0,1]:
            a=S[q&(np.arange(1024)%2==i)];template.append(float(len(a)*ss(a.mean(0)-avg)/allvar))
        t2={}
        for k in ['nat','NR','J','D','z0','z8','z14','fit14','branches14','wrong','add','dual','ext','rawadd','rawdual']:
            t2[k]=[int(sum(q&(win[k]==gold))),int(sum(q&(win['J']==gold)&(win[k]!=gold))),int(sum(q&(win['J']!=gold)&(win[k]==gold)))]
        out=dict(scaleFraction=1-float(ss(perp).sum()/allvar),fixedDirection=1-float(ss(perp).sum()/ss(y).sum()),
            offsetShare=sum(template),meanNorm=float(np.linalg.norm(avg)),ratio=float(np.mean(scale)/np.linalg.norm(avg)),score=t1,truth=t2)
        # signed changes when each downstream path is locked, relative to full dynamic variation
        out['lockImpact']=[float(ss(V[q]-y).sum()/allvar)for V in modes]
        out['frameGain']=[]
        for k in ['0','8','14']:
            V=f['p'+k][:,3:14]
            def dem(x):
                b=x[q].copy()
                for i in (0,1):
                    ii=(np.arange(1024)[q]%2==i);b[ii]-=b[ii].mean(0)
                return b
            out['frameGain'].append(gain(dem(S),dem(V)))
        metrics[label]=out
    write(R/(tag+'_metric.json'),metrics)
    v=metrics['object'];print(tag,'scale and axis share, offset / cosine, gains / within frame',*[round(v[k],4)for k in ['scaleFraction','fixedDirection','offsetShare']],v['score']['14'],v['frameGain'])
if __name__=='__main__':
    for tag in (sys.argv[1:] or MODELS):metric(tag)
