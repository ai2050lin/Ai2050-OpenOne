"""Single-query forecasts from pre-part name features and from terminal readout factors."""
from p4488_common import *
import p4488_record as rec
ROOT=BASE/'predict';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='2169f1830bba01d83e07808f9fc4010d7316484950204d9524e21cfe90c5391f'
MODE=['embed','end15','mean15','meanV','prior','selection','value','actual','adjacent','query','length','spell']
def prior():parent_check();checkmod(rec,PAR)
def design():
    return protocol(__file__,'predict','从单题物名前缀预报后段乘积写入及颜色变化',
        '保留名称词片的值向量，固定部位与长度条件下的读入比例，仍可预报单题物种端的响应。',
        '学名俗名混合开发，按部位分开核岭，读入选择、内容、位置、邻头、嵌入、词形和名称平均态比较。无实测配对作为输入。',
        'P4487 exposed, train only 47 genera separate from target families. Each test record independently '
        'predicts proxy mixed down write and single-deletion centered hue change. Row normalized, centered '
        'by dev inputs, intercept and ridge .25, one model per part. Primary prior = two heads values '
        'using developer conditional token probabilities and total masses (piecewise length interpolation, '
        'no query). Require R>.10 and gain>=.05 with positive family lower vs zero, mean embedding, '
        'length, spelling and selection only on single-record down AND interaction for both frames. '
        'Test output criterion separately. Also mean name hs15, terminal readouts, neighboring heads, '
        'actual assignment within each same genus via hidden 2x2 match, tie half. Identity requires '
        '>=.75, gain>=.10 vs spelling and embedding lower>0 both. 4000 family bootstrap seed4475. CPU 900s.',
        dict(record=PAR,features=MODE),['p4488_single.py','p4488_record.py'])
def weights(d,part,length):
    # Average attention density on [0,1], integrating fractional token overlaps.
    # For V, average the piecewise constant signal inside each target bin.
    k,v,q=f64(d['k']),f64(d['v']),f64(d['q'])
    valid=np.arange(10)[None,:]<length[:,None]
    scores=np.einsum('nhd,njd->nhj',q,k)/128**.5
    x=np.where(valid[:,None,:],scores,-np.inf);x=np.exp(x-x.max(-1,keepdims=True))
    prob=x/x.sum(-1,keepdims=True)
    mass=d['mass'].astype(float)
    pi=np.zeros_like(prob);V=np.zeros_like(v);m0=np.zeros_like(mass)
    for p0 in range(2):
        use=np.where(part[:DEV]==p0)[0]
        for n in range(1,11):
            test=(length==n)&(part==p0)
            if not test.any():continue
            m0[test]=mass[use].mean(0)
            a=np.arange(n)[None,:,None]/n
            b=np.arange(10)[None,None,:]/length[use,None,None]
            w=np.maximum(0,np.minimum(a+1/n,b+1/length[use,None,None])-np.maximum(a,b))
            pi[test,:,:n]=np.einsum('itj,ihj->ht',w*length[use,None,None],prob[use])/len(use)
            V[test,:n]=np.einsum('itj,ijd->td',w*n,v[use])/len(use)
    need(np.allclose(pi.sum(-1),1,atol=1e-10),'mass')
    return prob,pi,v,V,mass,m0,q
def parts(q):
    return (np.array([int(r['field']=='fruit') for r in q['cases']]),
            np.array([len(r['spans']['N']) for r in q['cases']]))
def words(rows):
    cols={};grams=[]
    for v in rows:
        s=' '+v['noun'].lower()+' '
        g=[s[i:i+3] for i in range(len(s)-2)]
        grams.append([cols.setdefault(k,len(cols)) for k in g])
    x=np.zeros((len(grams),len(cols)))
    for i,g in enumerate(grams):np.add.at(x[i],g,1)
    return x
def features(q):
    p0,length=parts(q);orig=getgrid()
    need(q['cases']==both(orig),'grid')
    yield 'embed',forecast.vectors(orig)
    yield 'end15',forecast.states(15)[:,0]
    yield 'mean15',np.repeat(np.load(rec.D/'mean15.npy'),2,axis=1).reshape(TOTAL,-1).astype(float)
    vec={}
    for l in HEAD:
        d=np.load(rec.D/f'head{l}.npz')
        w,pi,v,V,m,m0,q0=weights(d,p0,length)
        def mix(r,z,a,h=0):return np.einsum('ni,nij->nj',r[:,h],z)*a[:,h,None]
        for name,x in [('meanV',v.sum(1)/length[:,None]),('prior',mix(pi,v,m0)),('selection',mix(w,V,m)),
                       ('value',mix(w,v,m0)),('actual',mix(w,v,m)),('adjacent',mix(w,v,m,1)),('query',q0[:,0])]:
            vec.setdefault(name,[]).append(x)
    for name,x in vec.items():yield name,np.concatenate(x,1)
    yield 'length',np.eye(11)[length]
    yield 'spell',words(q['cases'])
def regression(x,part):
    # Linear weights on dev rows only, with unpenalized intercept.
    out=np.zeros((TOTAL-DEV,DEV));z=np.zeros_like(x)
    for p0 in range(2):
        dev=np.where(part[:DEV]==p0)[0];ix=np.flatnonzero(part==p0)
        z[ix]=pair.unit(x[ix]-x[dev].mean(0))
        test=ix[ix>=DEV];v=z[dev]
        a=((z[test]@v.T)@np.linalg.inv(v@v.T+.25*np.eye(len(v))))
        out[np.ix_(test-DEV,dev)]=a+(1-a.sum(1,keepdims=True))/len(dev)
    need(np.allclose(out.sum(1),1),'weights')
    return z,out
def identity(x):
    # Compare the sums of the two possible assignments (species order only for scoring).
    y=x.reshape(-1,2,2,2,x.shape[-1]);delta=y[:,:,0]-y[:,:,1]
    return (1+np.sign((delta[:,:,0]*delta[:,:,1]).sum((1,2))))*.5
def run(q,s):save(D/'source.json',dict(grid=digest(q),parent=PAR))
@threadpool_limits.wrap(limits=4)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    log('load',0,len(MODE)+1)
    part,_=parts(q);f=fam(q)
    X=np.load(rec.D/'scores.npy')
    effect=center(X[:,rec.idx('single')])-center(X[:,0])
    down=np.concatenate([f64(np.load(rec.D/f'write{l}.npy',mmap_mode='r')[:,1]) for l in BLOCKS[:3]],1)
    out={};matched={};saved={};table=[];stats=[]
    def analyze(k,z,pred,target,name):
        for frame,ix in panels():
            a=target[ix];u=pred[ix.start-DEV:ix.stop-DEV]
            for tag,x,y in [('single',a,u),('interaction',cross(a),cross(u))]:
                label=frame+'_'+name+'_'+tag
                den=(flat(x)**2).sum(1)
                error=(flat(x-y)**2).sum(1)
                v=out.setdefault(label,dict(zero=den));v[k]=error
    for j,(k,x) in enumerate(features(q)):
        need(k==MODE[j],'order')
        z,w=regression(x,part)
        guess=w@effect[:DEV]
        saved[k]=guess
        for frame,ix in panels():matched.setdefault(frame,{})[k]=identity(z[ix])
        analyze(k,z,guess,effect,'logit')
        analyze(k,z,w@down[:DEV],down,'down')
        log(k,j+1,len(MODE)+1)
    report={};ref=['zero','embed','length','spell','selection']
    for label,errs in out.items():
        den=errs['zero'];methods={}
        for k,v in errs.items():
            R=ratio(den-v,den,f)
            gain=ratio(v-errs['prior'],den,f)
            methods[k]=dict(R=R,gain_prior=gain)
            stats.append(dict(metric=label,method=k,R=R[0],low=R[1],high=R[2],gain=gain[0],lower=gain[1]))
        report[label]=dict(methods=methods,passed=methods['prior']['R'][0]>.1 and
            all(methods[k]['gain_prior'][0]>=.05 and methods[k]['gain_prior'][1]>0 for k in ref))
        saved[label]=np.stack(list(errs.values()))
    for label,v in matched.items():
        data={}
        for k,a in v.items():
            data[k]=dict(correct=float(a.sum()),rate=ratio(a,np.ones(len(a)),f),
                  gains={ref:ratio(a-v[ref],np.ones(len(a)),f) for ref in ['embed','spell']})
            data[k]['passed']=data[k]['rate'][0]>=.75 and all(r[0]>=.1 and r[1]>0 for r in data[k]['gains'].values())
        report[label+'_identity']=data
        for i in range(len(f)):
            table.append(dict(frame=label,family=str(f[i]),genus=q['cases'][DEV+8*i]['genus'],
                           **{k:float(a[i]) for k,a in v.items()}))
    if first:np.savez(D/'pred.npz',**saved)
    check=np.load(D/'pred.npz')
    need(all(np.array_equal(check[k],v) for k,v in saved.items()),'replay')
    log('done',len(MODE)+1,len(MODE)+1)
    return report,table,stats
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
