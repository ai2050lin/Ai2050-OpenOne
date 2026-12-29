"""Descriptive error attribution only. No norms derived here enter interventions."""
from p4739_score import *
def extra(tag):
    d=R/tag;rows=read(R/f'{tag}.json')['rows'];labels=read(d/'arms.json')
    data=np.load(d/'scores.npz');L=dict(zip(labels,center(data['logits'].astype(float))))
    f=np.load(d/'early.npz');m=np.load(d/'map.npz');w=np.load(d/'slope.npz');h=float(w['half'])
    ms=slope(w['modes'].astype(float),h);S=ms[0]
    gu=m['gu'].astype(float);j=int(m['j']);z=m['z'][:,:,j].astype(float)
    dg,du=(gu[2]-gu[1]).T;dz=z[2]-z[1];g,u=gu[1].T
    target=L['J']-L['D'];margin=np.diff(np.sort(L['J'])[:,-2:],axis=-1).ravel()
    pred=f['p14'];dose=f['dose14']
    report={};obj=np.arange(1024)<768
    for key,ix in dict(main=obj,flower=~obj,low=obj&(margin>0)&(margin<=.5)).items():
        if not ix.any():continue
        out={}
        def project(y,pieces):
            v=y[ix].ravel();den=v@v
            return [float(v@x[ix].ravel()/den)for x in pieces]
        out['dzSources']=project(dz,[u*dg,g*du,dg*du])
        out['isolation']=dict(upstreamGate=int(sum(ix&(dg*pred[:,0]>0))),upstreamUp=int(sum(ix&(du*pred[:,1]>0))))
        out['sensitivitySources']=project(S,[ms[3],ms[2]-ms[3],ms[1]-ms[3],ms[0]+ms[3]-ms[1]-ms[2]])
        out['forward']=dict()
        for k in ('0','8','14'):
            pred0=f['p'+k];J=pred0[:,3:14];v=f['dose'+k][:,None]
            out['forward'][k]={nm:gain(target[ix],B[ix])for nm,B in dict(direct=pred0[:,25:36],both=J*v,
                            fixed=f['mean'][None,3:14]*v,realS=S*v,realZ=J*dz[:,None],replay=S*dz[:,None],actual=L['z'+k]-L['D']).items()}
            out['forward'][k]['baseline']=gain(L['D'][ix]-f['mean'][14:25],pred0[ix,14:25]-f['mean'][14:25])
        # Exact and estimated gradients as flip alarms at fixed signed doses.
        W=L['D'].argmax(1)
        out['alarm']={}
        for name,r in [('plus',h),('minus',-h),('dose2.0',h*2),('dose-2.0',-h*2)]:
            truth=L[name].argmax(1);changed=truth!=W
            out['alarm'][name]={}
            for col,F in [('mean',f['mean'][None,3:14]),('hs14',pred[:,3:14]),('actual',S)]:
                end=(L['D']+r*F).argmax(1);alarm=end!=W
                out['alarm'][name][col]=[int(sum(ix&changed)),int(sum(ix&alarm)),int(sum(ix&changed&(end==truth))),int(sum(ix&~changed&alarm))]
        if key=='main':
            # Centering uses held-out labels only as retrospective strata.
            ids=np.array([r['gold']*2+r['frame'] for r in rows[:768]])
            def residual(x):
                v=x[:768].copy()
                for a in np.unique(ids):v[ids==a]-=v[ids==a].mean(0)
                return v
            out['within']={}
            for k in ('0','8','14'):
                q=f['p'+k]
                out['within'][k]=[gain(residual(t),residual(u))for t,u in [(dg,q[:,0]),(du,q[:,1]),(dz,q[:,2]),(S,q[:,3:14]),(target,q[:,25:36])]]
            out['templateRatio']=[float(np.sum(ss0[:768].reshape(384,2,-1).mean(0)**2)*384/np.sum(ss0[:768]**2))for ss0 in [dg,du,dz,S]]
            out['relativeVariation']=phy(S[:768]-S[:768].mean(0))/phy(S[:768])
        report[key]=out
    write(R/(tag+'_extra.json'),report)
    print(tag,'sources',report['main']['dzSources'],report['main']['sensitivitySources'])
if __name__=='__main__':
    for tag in (sys.argv[1:] or MODELS):extra(tag)
