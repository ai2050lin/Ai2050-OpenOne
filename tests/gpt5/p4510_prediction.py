"""Natural-only vs donor-assisted prediction. Forward copy direction only."""
from p4510_comparison import *
PRED=BASE10/'prediction';PD=PRED/'local'
def protocolp():
    return dict(phase=4510,scope=SCOPE10,receipt=None,script=file_sha(Path(__file__)),input=file_sha(D10/'index.json'),
        input2=file_sha(DB/'index.json'),prior=REF9,
        hypothesis='Changing the two heads produces effects predictable from natural products of same-species aliases on a same-color pair. Exposed post hoc. Forward copy only. No pretense of a blind test.',
        input_rule='F baseline including B34 natural RMS, gate/up and unaltered output for top only. At B31:33 project product differences peer minus self into B34 gate/up rows. Four sources: same name type, parallel OTHER name type, wrong part, and donor T-F. Last is conditional diagnostic ONLY. Compare calibration using other families from card only. All and static only. Exclude weighted from forecasting: pooled training targets built from different folds can depend on a test family. Predict actual in-place copy effect and both-head T separately.',
        method='For each source, set and target fit closed-form scalar on projected dz34 and separately on 10-color static readout Wfinal*down34[trio]. Use original unaltered F product as baseline and add modeled gate/up differences before SiLU. Additional simple baseline = corresponding other-name natural difference at B34 product or at 10-color output directly. No white movement predicted, insert zero in centered 10 delta. Top over 11 compared to precision-consistent events, report false changes.',
        rule='Primary other-name prediction R>.10 and gain>=.05 lower>0 over both other-name baseline and wrong part in all panels of product and 10-color. Both frames and single/double, both precisions 4000 family draws seed4475. Top descriptive. Failed cross-name results stop identity claims. CPU 256 MiB output.')
def features(q,log):
    i=np.arange(N);P={};names=['all','static']
    srcs=['same','alias','otherPart','donor']
    for l in [31,32,33]:
        z=f64(np.load(D10/f'z{l}.npy')).astype(float)
        ids=np.load(DB/f'ids{l}.npy')
        W=np.load(D10/f'rank{l}.npz')['projection'].astype(float)
        for source in srcs:
            if source=='donor':dz=z[:,1]-z[:,0]
            else:
                j=i^dict(same=0,alias=1,otherPart=4)[source]
                dz=z[j^2,0]-z[j,0]
            for m,k in enumerate(names):
                if m==0:v=dz@W.T
                else:
                    ix=ids[:,m-1];v=np.einsum('ni,kni->nk',np.take_along_axis(dz,ix,axis=1),W[:,ix])
                P[k,source]=P.get((k,source),0)+v
        log(str(l),l-30,6)
    x=f64(np.load(D/'x.npy')[:,0]).astype(float)
    path=HERE.parent.parent/'models'/'hf'/q['snapshot']['model']/'config.json'
    need(file_sha(path)==q['snapshot']['hashes']['config.json'],'config')
    rms=np.sqrt((x*x).mean(1)+read(path)['rms_norm_eps'])
    data=np.load(D10/'detail.npz')
    g=data['native_gate'][:,0].astype(float);u=data['native_up'][:,0].astype(float)
    fc=np.load(D10/'forecast.npz')['product']
    def f(g,u):return g*expit(g)*u
    for key,v in P.items():
        dg,du=np.split(v/rms[:,None],2,axis=1)
        P[key]=f(g+dg,u+du)-f(g,u)
    for j,k in enumerate(names[:2]):eq(P[k,'donor'],fc[:,j,0])
    return P

def scorep(q,log):
    p=protocol10()[0];verifyb(p)
    need(read(PRED/'protocol.json')==protocolp(),'forecast protocol')
    f=np.tile(fam(q).repeat(8),2);i=np.arange(N)
    pred=features(q,log)
    L=np.load(D/'rank.npz')['projection'][:,TRIO].astype(float)
    data=np.load(D10/'detail.npz')
    panel=dict(data07(D10));raw=np.load(D10/'scores.npz')
    reps={};tops={};coefficients={};tab=[]
    cases=[dict(case=r['case_id'],noun=r['noun']) for r in testrows(q)]
    for j,m in enumerate(['all','static']):
        for dest,b0 in [('copy',2+2*j),('T',1)]:
            scope=m+'_'+dest
            for key,source in [('product',{k:data[k+'_product'].astype(float) for k in panel}),('ten',{k:v['ten'] for k,v in panel.items()})]:
                y=source['native']
                t=y[:,b0]-y[:,0]
                estimates={};tag=scope+'_'+key
                for name in ('same','alias','otherPart','donor','simple'):
                    if name=='simple':x=y[i^3,0]-y[i^1,0]
                    else:
                        x=pred[m,name]
                        if key=='ten':x=x@L.T
                    out=np.empty_like(t);coef={}
                    for h in np.unique(f):
                        train=(i<680)&(f!=h)
                        beta=float(np.sum(x[train]*t[train])/max(1.e-15,np.sum(x[train]**2)))
                        out[f==h]=x[f==h]*beta;coef[str(h)]=beta
                    coefficients[tag+'_'+name]=coef;estimates[name]=out
                    if key=='ten':
                        tops0=[raw[k][:,[0,b0],:11].argmax(2) for k in ('native','tail32')]
                        a,c=tops0;ok=(a==c).all(1);flip=ok&(a[:,0]!=a[:,1])
                        guess=(raw['native'][:,0,:11]+np.insert(out,9,0.,axis=1)).argmax(1)
                        tops[scope+'_'+name]=dict(events=int(flip.sum()),hits=int((flip&(guess==a[:,1])).sum()),
                            unchanged=int((ok&~flip).sum()),extra=int((ok&~flip&(guess!=a[:,0])).sum()))
                        for r,z in zip(cases,guess):r[scope+'_'+name]=q['design']['colors'][int(z)]
                for mode,array in source.items():
                    for frame,v in views07(array):
                        a0,b1=frame.split('_')
                        w={k:segment(a,FRAMES.index(a0),b1) for k,a in estimates.items()}
                        label=tag+'_'+mode+'_'+frame;result=reps[label]={}
                        for k,g in w.items():
                            target=v[b0]-v[0]
                            s=stats99(q,target,g,w['simple'])
                            eq(score0(target,g),s['R'][0])
                            u=stats99(q,target,g,w['otherPart'])['gain']
                            result[k]=dict(R=s['R'],gain=s['gain'],part=u,
                                passed=bool(k=='alias' and s['R'][0]>.10 and all(a[0]>=.05 and a[1]>0 for a in [s['gain'],u])))
                            tab.append(dict(panel=label,source=k,R=s['R'][0],low=s['R'][1],high=s['R'][2],gain=s['gain'][0],
                                gainLower=s['gain'][1],partGain=u[0],partLower=u[1],passed=result[k]['passed']))
        log(m,4+j,6)
    log('complete',6,6)
    return dict(results=reps,top=tops,coefficients=coefficients,protocol=digest(protocolp())),cases,tab
if __name__=='__main__':
    bind();quota(BASE10);PRED.mkdir(exist_ok=True)
    if not (PRED/'protocol.json').exists():b.host.freeze(PRED/'protocol.json',protocolp())
    run_stage(PRED,scorep)
