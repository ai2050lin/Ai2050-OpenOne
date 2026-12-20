"""Does signed pre-part B11 explain individual V and measured color contrasts on other families?"""
from p4498_base import *
import p4498_signed as sg,p4498_bridge as failed,p4494_verify as av
import p4489_span as seen,p4488_factor as factor
ROOT=BASE/'aligned';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='c60e9ffe20ce3040f0a96ed8340ee2575bf29942a2e90af572cec52d7fcdf175'
BAD='8fe8d31a30d54337730642d69d52c1238b52e2f4b4eb5b2ee811e93b730fc4f6'
def prior():failed.prior();av.bad(failed,BAD,'baseline')
def design():
    return plan98(__file__,'aligned','按评估表原顺序从自然 B11 写入预报两头 V 和颜色的物种个体差',
      '同属同花色条件下，自然名称末段之前的门乘积与下投影能预报两头 V 的物种差，并能预报固定内容后的颜色效应。',
      '使用完整命名段。区分只靠物名的预测、给定本题注意力的诊断、换成真实学名或俗名后的信号转移。',
      'Existing P4489 V rows gamma and P4488 real replacement. Pairs ordered independently of plant '
      'names in the predictor by antisymmetry. Targets A-B per genus/name, V mean over tokens, '
      'B28/H6 and B30/H5 terminal natural-minus-developer V contribution under own attention '
      'and P4488 actual natural minus V replacement centered ten scores. Also flower-fruit double. '
      'Predict from unit-normalized mean features using normalized difference linear kernel, ridge '
      '.25, train card only excluding entire family, separately by name form. Evaluate same-name '
      'and known other-name input. Compare to length/spelling and embedding, abs and hs15. '
      'J applied using true local derivatives diagnostic only. Frozen V rows and gamma applied to B11 '
      'down alone with mean development inverse RMS and leave-family-out scalar: direct white-box '
      'V diagnostic, channel roll control. R>.1 gain>=.05 lower>0 over zero, lexical, embedding, '
      'and absolute counterpart per V and measured color effects including double difference on both '
      'frames required for signed predictive claim. Report direct projection and transfer separately. '
      'P4488 factor already excludes dev rows. Require all 1360 exact baseline and V branch vs upstream first 15; no change in fitting. Known 44 families bootstrap4000 seed4475 CPU 900s 72MiB.',
      dict(signed=PAR,regularization=.25,failed=BAD),['p4498_signed.py','p4498_bridge.py','p4494_verify.py'])
def run(q,s):save(D/'source.json',dict(grid=digest(q),parent=PAR))
def pairdiff(x):
    # 680 name rows -> 2 frames x 85 genera x 2 forms. No dependent part input.
    z=x.reshape(2,85,2,2,-1)
    return z[:,:,0]-z[:,:,1]
def splitdiff(x):
    z=x.reshape(2,85,2,2,2,-1)
    return (z[:,:,:,0]-z[:,:,:,1]).transpose(0,1,3,2,4)
def targets(q):
    rows,ix,n,tok=flatnames(q)
    slot=np.load(seen.D/'slots.npz')
    use=slot['si']>=DEV//2
    need(np.array_equal(slot['ids'][use],np.concatenate(tok)),'token identity')
    vec=[];direct=[];head=[]
    down=f64(np.load(sg.D/'down.npy'))
    for l in HEAD:
        p=np.load(seen.D/f'b{l}.npz')
        V=f64(p['raw'][use])
        vec.append(pool98(V,n))
        # No target-layer states, RMS or attention values enter this estimate.
        A=f64(p['V'])*f64(p['gamma'])[None]
        z=pool98(down,n)@A.T*float(p['norm'][~use].mean())
        direct.append(z)
        a=packet(l,q);head.append(source(a[2],a)[DEV:])
    V=np.concatenate(vec,-1)
    dv=np.concatenate(direct,-1)
    actual0=np.concatenate(head,-1)
    x=np.load(factor.D/'scores.npy')
    need(len(x)==1360,'length')
    orig=np.load(upstream.D/'scores.npy')
    for arm in ['base','self','v']:need(np.array_equal(x[:,factor.idx(arm),:15],orig[:,upstream.idx(arm),:15]),'branch')
    need(np.array_equal(x[:,0,:11],np.load(pp.D/'scores.npy')[:,0,:11]),'baseline')
    y=ten(center(x[:,0])-center(x[:,factor.idx('v')]))
    return dict(V=pairdiff(V),head=splitdiff(actual0),color=splitdiff(y)),pairdiff(dv),splitdiff(ft.fixedJ()(actual0))
def channels(q):
    _,L=bank98(q)
    a=np.arange(680).reshape(-1,4)[:,:2].ravel()
    def gen(L):
        M=L[np.ix_(a,a)]+L[np.ix_(a+2,a+2)]-L[np.ix_(a,a+2)]-L[np.ix_(a+2,a)]
        n=np.sqrt(np.maximum(np.diag(M),1e-14))
        return M/n[:,None]/n[None,:]
    yield 'lex',gen(L)
    for key,x in sg.vectors(q):
        if key.endswith('End') or key=='spell':continue
        z=unit0(x)
        yield key,gen(z@z.T)
    x=np.load(rec.D/'mean15.npy').reshape(-1,5120)[DEV//2:].astype(float)
    z=unit0(x)
    yield 'hs15',gen(z@z.T)
def operators(k,f,other):
    grid=np.arange(340).reshape(2,85,2)
    A=np.zeros((340,170))
    for group in np.unique(f):
        for a in [0,1]:
            tr=grid[0,f!=group,a]
            dest=grid[:,f==group,a].ravel()
            src0=dest^int(other)
            alpha=np.linalg.solve(k[np.ix_(tr,tr)]+.25*np.eye(len(tr)),k[np.ix_(tr,src0)]).T
            A[np.ix_(dest,tr)]=alpha
    need((A[np.tile(f.repeat(2),2)[:,None]==f.repeat(2)[None,:]]==0).all(),'LOFO')
    return A
def physical(d,V,f):
    y=np.zeros_like(V)
    for group in np.unique(f):
        tr=f!=group
        t=d[0,tr]
        gain=np.sum(t*V[0,tr],axis=(0,2))/np.sum(t*t,axis=(0,2))
        y[:,~tr]=d[:,~tr]*gain[None,None,:,None]
    return y
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    log('input',0,10)
    obs,d,j=targets(q);f=fam(q)
    predictors={k:dict(zero=v*0,alias=v[:,:,::-1]) for k,v in obs.items()}
    predictors['color']['givenJ']=j
    predictors['V']['project']=physical(d,obs['V'],f)
    predictors['V']['roll']=physical(np.roll(d,1,axis=-1),obs['V'],f)
    for i,(key,K) in enumerate(channels(q)):
        for other in [False,True]:
            A=operators(K,f,other)
            for name,y in obs.items():
                p=(A@y[0].reshape(170,-1)).reshape(y.shape)
                predictors[name][('cross_' if other else '')+key]=p
        log(key,i+1,10)
    out=[];tab=[];z={};save0={}
    for mode,yy in obs.items():
        data=predictors[mode]
        save0[mode]=yy
        for k,x in data.items():
            if k not in ['zero','alias']:save0[mode+'_'+k]=x.astype('f')
        for frame,fr in enumerate(FRAMES):
            for method in ['single','interaction'] if mode!='V' else ['single']:
                def op(u):
                    w=u[frame]
                    return w if method=='single' else w[:,:,0]-w[:,:,1]
                y=op(yy)
                tag=mode+'_'+fr+'_'+method
                a=z[tag]={}
                for k,p in data.items():
                    if k=='zero':continue
                    v=op(p)
                    r=a[k]=fitstat(y,v,np.zeros_like(y),f)
                    core=k.replace('cross_','')
                    if core in ['down','product']:
                        pre='cross_' if k.startswith('cross_') else ''
                        alt=['lex','embed',core+'Abs','hs15']
                        r['gainOver']={b0:fitstat(y,v,op(data[pre+b0]),f)['gain'] for b0 in alt}
                        r['joint']=bool(r['passed'] and all(r['gainOver'][b0][0]>=.05 and r['gainOver'][b0][1]>0 for b0 in alt[:3]))
                    out.append(dict(mode=mode,frame=fr,metric=method,arm=k,R=r['R'][0],
                            low=r['R'][1],high=r['R'][2],passes=r.get('joint')))
                for g,row in enumerate(names(q)[:340:4]):
                    tab.append(dict(case=tag+'_'+str(g),genus=row['genus'],family=row['family'],
                          **{k:float(np.linalg.norm(y[g]-op(data[k])[g])) for k in ['zero','embed','product','down','cross_product','cross_down','hs15']}))
    if first:np.savez(D/'prediction.npz',**save0)
    with np.load(D/'prediction.npz') as w:
        need(all(np.array_equal(w[k],v) for k,v in save0.items()),'replay')
    log('done',10,10)
    return z,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
