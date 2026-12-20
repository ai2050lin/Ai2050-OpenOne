"""Pair-antisymmetric shifts across names vs unedited natural endpoint and lexical baselines."""
from p4545_base import *
from p4545_effects import fixtures,NAMES
from p4545_baseline import protocol45
DESIGN=dict(SCOPE45,
 question='Exploratory contrast defined during propagation before endpoint. Within each pair remove the common response to swapping by taking half the forward minus reverse changes. Compare directions across alias and scientific name to the unperturbed B-A between-species vector. A high correlation can be caused by common spelling; report strict no shared tokens in the name quartet and equal end tokens separately. Equal genus and family bootstrap. No selection of checkpoints by outcome. Compute mean pair dot products normalized by pooled power, no effect for zero directions. Reference margin diagnostic for original natural scores vs antisymmetric changes.',
 inference='Separate raw endpoints (natural activations), causal restricted effects, matched-versus-swapped identity is diagnostic only. R below zero worse than predicting zero. These R values use unscaled transfer. See cross for separate out-of-family calibration. No new independent validation.')
def run(d,store):
    z,L,m,match=fixtures()
    shape=(726,2,2,2);allrows=np.arange(5808).reshape(shape)
    q=np.load(D/'panel/local/ids.npz')
    starts=q['start'];end=q['end'];tok=q['tok'];same=z['same']
    seq=[set(w[s:e+1])for w,s,e in zip(tok,starts,end)]
    clean=np.array([not (seq[a]|seq[b])&(seq[a+4]|seq[b+4]) for a,b in allrows[:,0,0]])
    disjoint=(same[::8]&same[4::8])
    groups=[]
    for pool,h in [('primary',np.arange(726)<413),('same',np.arange(726)>=413)]:
        for subset,take in [('all',h),('noTokens',h&clean),('bothEnd',h&disjoint)]:
            a=allrows[take,0,0,0];f=m['family'][a];g=m['genus'][a]
            if len(set(f))<4:continue
            groups.append((dict(pool=pool,subset=subset,n=len(a),genera=len(set(g)),families=len(set(f))),take,group(f,g)))
    align=[];compare=[];bref=[]
    def test(mode,arm,delta,original=None):
        # delta: species pair, register, order, dimension; donor B minus recipient A orientation
        for rec,take,agg in groups:
            for order in [0,1]:
                y=delta[take,:,order].astype(float)
                x=y[:,0];v=y[:,1];X,Y,C=agg([sq(x),sq(v),dot(x,v)]).T
                if not ((X>0)&(Y>0)).all():continue
                rr=dict(**rec,mode=mode,arm=arm,order=order)
                bounds(rr,'cos',C/np.sqrt(X*Y))
                ratios(rr,agg,positive=((dot(x,v)>0).astype(float),np.ones(len(x))))
                align.append(rr)
                if original is None:continue
                for r in [0,1]:
                    t0=original[take,r,order].astype(float);g=y[:,r];u=y[:,1-r]
                    x1,yt,cross1,xx,cross2=agg([sq(g),sq(t0),dot(g,t0),sq(u),dot(u,t0)]).T
                    if not (yt>0).all():continue
                    row=dict(**rr,reg=r)
                    bounds(row,'within',cross1/np.sqrt(yt*x1));bounds(row,'cross',cross2/np.sqrt(yt*xx))
                    bounds(row,'withinR',(2*cross1-x1)/yt);bounds(row,'crossR',(2*cross2-xx)/yt)
                    compare.append(row)
    def diff(x):
        a=x.reshape(*shape,-1)
        return a[:,:,:,1]-a[:,:,:,0]
    ids=z['ids'];u,j=np.unique(ids,return_inverse=True)
    for layer in [0,4,8,12,16,20,24,28,30]:
        clean0=unpack(oldstates(u,layer)).astype(np.float32)
        if layer==12:
            base=np.load(D/'route/local/hs12.npy',mmap_mode='r')
            require(np.array_equal(unpack(base[:,0]),clean0[j]),'anchor')
        norm=np.linalg.norm(clean0,axis=1,keepdims=True)
        test('hs'+str(layer),'natural',diff((clean0/norm)[j]))
        print(now(),'hs',layer,flush=True)
    arrays=dict(**L,V28=unpack(z['V28']),V30=unpack(z['V30']))
    for key,v in [*arrays.items(),('hs12',np.load(D/'route/local/hs12.npy',mmap_mode='r'))]:
        source=key=='hs12'
        y=unpack(v[:,0]).astype(np.float32) if source else v[:,0]
        natural=diff(y);test(key,'naturalRaw',natural)
        tags=['W','near','top32'] if source else ['W','top1','top8','top32','drop32','V','K','near','pinMLP','oracle256']
        for arm in tags:
            x=unpack(v[:,['F','W','top32','near'].index(arm)]).astype(np.float32) if source else v[:,NAMES.index(arm)]
            delta=-.5*diff(x-y)
            test(key,arm,delta,natural)
            if key not in L:continue
            for rec,take,agg in groups:
                if rec['pool']!='primary':continue
                for r in [0,1]:
                    for o in [0,1]:
                        a,b=m['gold'][allrows[take,r,o]].T;ii=np.arange(len(a))
                        def gap(ar):
                            f=ar[take,r,o];return f[ii,b]-f[ii,a]
                        rr=dict(**rec,mode=key,arm=arm,reg=r,order=o)
                        ratios(rr,agg,natural=(gap(natural),np.ones(len(a))),path=(gap(delta),np.ones(len(a))))
                        bref.append(rr)
    for k,v in [('align',align),('endpoint',compare),('margin',bref)]:check41(d,k+'.csv',v,store)
    print('contrast',len(align),len(compare),len(bref))
if __name__=='__main__':
    calc(protocol45('contrast',DESIGN,['baseline','effects','contrast'],['baseline']),run)
