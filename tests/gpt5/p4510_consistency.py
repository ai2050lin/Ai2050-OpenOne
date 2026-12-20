"""Compare actual species-specific contrasts over names vs frames. Observational diagnostic."""
from p4510_scores import *
AC=BASE10/'consistency'
def spec():
    return dict(phase=4510,scope=SCOPE10,receipt=None,script=file_sha(Path(__file__)),prior=file_sha(D10/'index.json'),
       reason='Post hoc after low alias transfer. Check whether the measured treatment itself is concordant when changing name vs changing frame. Not a ceiling, no new significance claim.',
       method='Per genus and part, take A minus B at each name and frame. T minus F actual B31..33 product response, B34 trio and ten scores, native and tail when available. Also compare natural F differences. C = 2 sum dot / total squared norm. Bootstrap difference Cframe-Cname paired across families. Include all 85 and baseline-correct 21 separately. No re-selection.')
def run(q,log):
    need(read(AC/'protocol.json')==spec(),'protocol')
    report={};tab=[];rows=[]
    def compare(label,x):
        v=x.astype(float).reshape(2,85,2,2,2,-1)
        v=v[:,:,:,0]-v[:,:,:,1]
        for j,p in enumerate(('flower','fruit')):
            a=v[:,:,j].transpose(1,0,2,3)
            n=(a*a).sum((1,2,3))
            cross=lambda b:(a*b).sum((1,2,3))
            c=cross(a[:,::-1]);m=cross(a[:,:,::-1]);w=cross(a[:,::-1,::-1])
            for i in range(85):
                rows.append(dict(case=label+'_'+p+'_'+str(i),den=n[i],frame=c[i],name=m[i],both=w[i]))
            for g,ok in [('all',np.ones(85,bool)),('known',jt.rowsets(q))]:
                k=label+'_'+p+'_'+g
                measure=lambda r:ratio(r[ok],n[ok],fam(q)[ok])
                out=report[k]=dict(frame=measure(c),name=measure(m),gap=measure(c-m),both=measure(w),genera=int(ok.sum()),
                  families=len(set(fam(q)[ok])),positiveName=int((m[ok]>0).sum()),positiveFrame=int((c[ok]>0).sum()))
                tab.append(dict(panel=k,frame=out['frame'][0],name=out['name'][0],gap=out['gap'][0],lo=out['gap'][1],
                    hi=out['gap'][2],both=out['both'][0],genera=out['genera'],families=out['families']))
    for l in [31,32,33]:
        z=f64(np.load(D10/f'z{l}.npy')).astype(float)
        compare('natural_B'+str(l),z[:,0]);compare('heads_B'+str(l),z[:,1]-z[:,0])
        log(str(l),l-30,5)
    d=np.load(D10/'detail.npz')
    for k,(mode,z) in enumerate(data07(D10)):
        for part,a in [('product',d[mode+'_product'].astype(float)),('ten',z['ten'])]:
            compare(mode+'_'+part+'_natural',a[:,0])
            for name,i in [('heads',1),('all',2),('static',4)]:compare(mode+'_'+part+'_'+name,a[:,i]-a[:,0])
        log(mode,4+k,5)
    return report,rows,tab
if __name__=='__main__':
    bind();quota(BASE10);AC.mkdir(exist_ok=True)
    if not (AC/'protocol.json').exists():b.host.freeze(AC/'protocol.json',spec())
    run_stage(AC,run)
