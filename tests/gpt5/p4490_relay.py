"""Separate nonlinear and directional effects upstream, in terminal values and in scores."""
from p4490_base import *
ROOT=BASE/'relay';D=ROOT/'local';PF=ROOT/'preflight.json'
def prior():prior90()
def design():
    return plan90(__file__,'relay','双向小扰动从物名传到颜色时方向在哪里丢失',
      '小扰动的直达近似在两头 V 处仍保留方向，主要误差产生在颜色读出阶段。',
      '对称正反分为奇部、偶部。在相同题比较双头 V、经 O 投影的两头贡献之和、B34/9998 与末位颜色，检查两头单开后能否相加。',
      'Reanalyse frozen P4489 symmetric tensors. Zero dose = nominal in same pinned condition. '
      'In each 8-block window report per-case and species x part interaction. Odd = (positive minus negative)/2, '
      'even = midpoint minus self. Squared norm fraction even on total odd+even, compare shifted. '
      'Direct-path alignment uses cosine over all rows and unscaled R. Primary claim downstream loss only if '
      'V direct-vs-live odd cosine >=.70 lower>.5 and V minus logit cosine >=.20 lower>0 and '
      'score R<.10 in both frames, both metrics, both windows. Second claim additivity if two separate '
      'head changes summed predict live score odd with R>=.8 lower>=.7 on all; compare large one-sided '
      'P4489 at actual dose separately. No pure quantization estimate from these runs. 4000 family samples '
      'seed4475. CPU only 900s, 72 MiB. No independent confirmation.',
      dict(arms=sym.ARMS,windows=[5,20]))
def run(q,s):save(D/'source.json',dict(grid=digest(q),raw=balanced.PAR,upstream=sym.PAR))
def cosine(a,b0,f):
    def corr(idx):
        return idx[0]/np.sqrt(np.maximum(idx[1]*idx[2],1e-30))
    _,ids=np.unique(f,return_inverse=True)
    v=np.stack([np.bincount(ids,weights=x) for x in (scal(a,b0),energy(a),energy(b0))])
    rep=np.random.default_rng(4475).integers(v.shape[1],size=(4000,v.shape[1]))
    return corr(v.sum(1)),corr(v[:,rep].sum(2))
def bounds(p):
    return [float(p[0]),*np.quantile(p[1],[.025,.975]).tolist()]
def parts2(x,l):
    def response(k,sign):
        return x[:,sym.idx(k+str(l)+sign)]-x[:,1]
    def pair0(k):
        p,m=response(k,'+'),response(k,'-')
        return (p-m)*.5,(p+m)*.5
    return {k:pair0(k) for k in sym.KINDS}
def values(q):
    # d = natural - changed. Signed changes are measured from the pinned self condition.
    vv=[];OO=[]
    for l in HEAD:
        z=np.load(sym.D/f'd{l}.npy').astype(float).transpose(1,0,2)
        need(z.shape==(1360,sym.L-3,128),'shape')
        w=np.zeros((len(z),sym.L,128))
        w[:,2]=-actual(l,q)[DEV:]
        w[:,3:]=-z
        for left in [5,20]:
            for sign in ['-','+']:
                own=w[:,sym.idx('only'+str(l)+str(left)+sign)]
                off=w[:,sym.idx('only'+str(58-l)+str(left)+sign)]
                need(np.array_equal(own,w[:,sym.idx('live'+str(left)+sign)]) and not np.any(off),'head')
        vv.append(w);OO.append(f64(np.load(span.D/f'b{l}.npz')['O']))
    mat=np.linalg.qr(np.concatenate(OO,1),mode='r')
    return np.concatenate(vv,-1),mat
def describe(x,ref,f):
    a,e=x['live'];w,t=x['wrong'];d,b0=x['direct']
    n=a-w
    frac=lambda u,v:ratio(energy(v),energy(u)+energy(v),f)
    return dict(even=frac(a,e),wrong=frac(w,t),direct=frac(d,b0),
                size=ratio(energy(a),energy(w),f),net=align(n,ref,f),direction=bounds(cosine(a,d,f)),
                R=fitstat(a,d,w,f)['R'],scaled_upper=float(cosine(a,d,f)[0]**2),
                sum_heads=fitstat(a,x['only28'][0]+x['only30'][0],w,f)['R'])
@threadpool_limits.wrap(limits=4)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *args:None
    contract(q);f=fam(q);log('read',0,5)
    V,T=values(q);Y=center(np.load(sym.D/'scores.npy'))
    U=center(np.load(upstream.D/'scores.npy'))
    Z=f64(np.load(sym.D/'b34.npz')['z'])[:,:,None]
    need(np.array_equal(U[:,:3],Y[:,:3]),'replay')
    tab=[];summary=[];out={};stored={}
    for i,name in enumerate(FRAMES):
        sel=slice(i*HOLD,(i+1)*HOLD);r={};out[name]=r;data=dict(V=V[sel],Osum=V[sel]@T.T,Z=Z[sel],Y=Y[sel])
        for j,l in enumerate([5,20]):
            ix=str(l);a={};r[ix]=a
            for key,fn in [('single',lambda x:x),('interaction',cross)]:
                z={};a[key]=z;co=[]
                for mode,x in data.items():
                    v=parts2(x,l)
                    v={k:tuple(fn(d) for d in t) for k,t in v.items()}
                    obj=describe(v,fn(x[:,1]-x[:,2]),f)
                    z[mode]=obj
                    if mode in ['V','Y']:co.append(cosine(v['live'][0],v['direct'][0],f))
                    if key=='single' and mode in ['V','Y']:
                        stored[f'{name}_{l}_{mode}']=np.stack([energy(v['live'][0]),energy(v['live'][1]),
                          energy(v['wrong'][0]),energy(v['wrong'][1]),energy(v['direct'][0]),
                          scal(v['live'][0],v['direct'][0]),energy(v['live'][0]-v['only28'][0]-v['only30'][0])],1)
                    summary.append(dict(frame=name,window=l,metric=key,boundary=mode,**{k:d[0] for k,d in obj.items() if isinstance(d,list)}))
                z['gap']=bounds(tuple(x-y for x,y in zip(*co)))
                z['loss']=bool(z['V']['direction'][0]>=.7 and z['V']['direction'][1]>.5 and
                        z['gap'][0]>=.2 and z['gap'][1]>0 and z['Y']['R'][0]<.1)
                z['add']=bool(z['Y']['sum_heads'][0]>=.8 and z['Y']['sum_heads'][1]>=.7)
                ux=U[sel]
                def arm(k):return fn(ux[:,upstream.idx(k+ix)]-ux[:,1])
                z['large_sum']=fitstat(arm('live'),arm('only28')+arm('only30'),arm('wrong'),f)['R']
            for g in range(85):
                tab.append(dict(frame=name,window=l,genus=q['cases'][DEV+i*HOLD+8*g]['genus'],family=str(f[g]),
                            **{k+str(t):float(d) for k in ['V','Y'] for t,d in enumerate(stored[f'{name}_{l}_{k}'][g])}))
            log(name+ix,2*i+j+1,5)
    if first:np.savez(D/'family_inputs.npz',**stored)
    with np.load(D/'family_inputs.npz') as old:need(all(np.array_equal(old[k],v) for k,v in stored.items()),'raw')
    log('done',5,5)
    return out,tab,summary
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
