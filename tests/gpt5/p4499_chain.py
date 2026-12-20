"""A frozen QK calculation from token-wise B11 and part-visible hs23, no real late attention or J."""
from p4499_base import *
import p4499_field as cap,p4499_route as route,p4499_early as early
ROOT=BASE/'chain';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='ec57fb0cdb893962b8c3f6cec23fe8f4d059b6743ff457b548b28c8ec79d5964'
def prior():early.prior();checkmod(early,PAR)
def design():
    return plan99(__file__,'chain','从名称各词片的 B11 乘积和看完问题后的 hs23 重建花果选择',
     '用预测的 Q 和 K 在真实位置上计算名内权重，配合总量预测和估计的末段导数，能改进同色近邻的花果双差。',
     '去旋转后逐词片预测键，再恢复本题的真实位置。比较预测总量、预测外部配分、先验、反向、实际后层控制和直接颜色预测。',
     'Exploratory on old species. Reuse P4498 signed/abs and token V; P4499 hs23 Q,J and log mass '
     'ridge .25, train only card excluding family. Predict name K per token from unrotated post-RoPE '
     'using actual token index (inverse table) then rotate, softmax Q.K. Primary signed+hs23, direct '
     'logit mass regression. Separately estimate outside log sum; compare shared Q, name embedding, '
     'unsigned, no rotation, reversed part, developer m, held real K/Q/m/V/J labeled conditional. '
     'Require signed R>.10 gain>=.05 lower>0 vs frozen read with same J, unsigned, embed for D, and '
     'also direct hs23 for centered native ten response. Both frames species contrast and double. '
     'No true late values in main forecast. No address or mechanism claim from regression alone. '
     '4000 family resamples seed4475. CPU900s disk72MiB.',dict(early=PAR),['p4499_field.py','p4499_route.py','p4499_early.py'])
def learn(q,log):
    sel,out,n=masks99(q);rot=route.phase(q)
    rows,ix,sizes,tok=flatnames(q)
    pos=np.concatenate([v['spans']['N'] for v in rows])
    part=np.arange(N)//4%2
    need(np.array_equal(np.where(sel[part==0])[1]-(64-n[part==0]).repeat(sizes),pos),'name indices')
    features=[];norm=[]
    for l in HEAD:
        Q,K,a,b,m,_,_=cap.terms(q,l)
        raw=K[part==0][sel[part==0]]
        val=rot(raw,True,pos)
        need(np.allclose(rot(val,False,pos),raw,atol=1e-9),'angles')
        features.append(val);norm.append(np.stack([logit(m),b],axis=1))
    target=np.concatenate(features,1)
    w=early.weights(q,next(a for k,a in early.kernels(q) if k=='hs23'))
    co=np.stack(norm,1)
    pred=dict(scalar=(w@co[:680].reshape(680,-1)).reshape(co.shape))
    f=tk.inputs(q)[2]
    for i,(key,x) in enumerate(tk.features(tok)):
        if key=='down':continue
        W,_=tk.solver(x,f)
        pred[key]=(W@target[:len(f)]).astype('f')
        log(key,i+1,3)
    return pred
@threadpool_limits.wrap(limits=4)
def run(q,s):
    save99(D,q,PAR)
    np.savez(D/'keys.npz',**learn(q,cpu_log(D)))
def assemble(q,info):
    n,tok,_,_=tk.inputs(q);ix=panel(q)[0];rot=route.phase(q)
    pos=np.concatenate([v['spans']['N'] for v in names(q)])
    ok=np.arange(10)<n[:,None];r=np.arange(N)
    Q,J,y,old,actual=early.observations(q)
    def pad(x):
        z=np.zeros((680,10,128));z[ok]=x
        return z[ix]
    late=np.load(early.D/'estimates.npz')
    W=early.weights(q,next(a for k,a in early.kernels(q) if k=='hs23'))
    predJ=(W@J[:680].reshape(680,-1)).reshape(J.shape)
    need(np.allclose(early.apply99(predJ,old),late['hs23_pred'],atol=1e-8),'J frozen')
    token=dict(np.load(tk.D/'token.npz'));sel=dict(np.load(rd.D/'selectors.npz'))
    pieces={};diag={}
    for h,l in enumerate(HEAD):
        sl=slice(h*128,h*128+128)
        realK=f64(np.load(rec.D/f'head{l}.npz')['k'][DEV:])
        w,pi,V,T,m,m0,_=[x[DEV:] for x in packet(l,q)]
        w,pi,m,m0=w[:,0],pi[:,0],m[:,0],m0[:,0]
        U=late['hs23_q'][:,sl].astype(float)
        K=pad(rot(info['product'][:,sl].astype(float),False,pos))
        P=pad(token['product'][:,sl])
        def mix(key,weights,mass,value):
            d=np.einsum('ij,ijt->it',mass[:,None]*weights,value-T)
            pieces.setdefault(key,[]).append(d)
        def add(key,u,k,v,mass=None,unrot=False):
            a=np.einsum('id,itd->it',u if unrot else rot(u),k)/128**.5
            a=np.where(ok[ix],a,-np.inf);b=logsumexp(a,axis=1)
            pr=np.exp(a-b[:,None])
            if mass is None:mass=expit(info['scalar'][:,h,0])
            elif isinstance(mass,str):mass=expit(b-info['scalar'][:,h,1])
            mix(key,pr,mass,v)
            diag.setdefault(l,{})[key]=(pr,mass)
        add('main',U,K,P);add('shared',late['prior_q'][:,sl].astype(float),K,P)
        add('outside',U,K,P,'b');add('reverse',U[r^4],K,P)
        add('devMass',U,K,P,m0)
        add('noPos',U,pad(info['product'][:,sl].astype(float)),P,unrot=True)
        for k in ['unsigned','embed']:
            add(k,U,pad(rot(info[k][:,sl].astype(float),False,pos)),pad(token[k][:,sl]))
        add('givenQ',Q[:,sl],K,P);add('givenK',U,realK,P)
        add('givenM',U,K,P,m);add('givenV',U,K,V)
        add('givenQK',Q[:,sl],realK,P)
        add('all',Q[:,sl],realK,V,m)
        mix('givenW',w,expit(info['scalar'][:,h,0]),P)
        diag[l]['truth']=(w,m);diag[l]['prior']=(pi,m0)
    heads={k:np.concatenate(v,axis=1) for k,v in pieces.items()}
    need(np.allclose(heads['all'],actual,atol=1e-8),'all')
    heads['read']=old
    colors={k:early.apply99(predJ,v) for k,v in heads.items()}
    colors.update(direct=late['hs23_direct'],givenJ=early.apply99(J,heads['main']))
    return diag,dict(head=(actual,heads),color=(y,colors))
@threadpool_limits.wrap(limits=4)
def score(q,s,first):
    info=dict(np.load(D/'keys.npz'))
    if not first:
        other=learn(q,lambda *a:None)
        need(all(np.array_equal(info[k],v) for k,v in other.items()),'replay')
    diag,obs=assemble(q,info)
    z={};tab=[];out=[]
    def block(tag,t,pred,ctls):
        g=z[tag]={}
        for k,v in pred.items():
            a=g[k]=stats99(q,t,v)
            if k=='main' and ctls:
                a['gains']={c:stats99(q,t,v,pred[c])['gain'] for c in ctls}
                a['ok']=bool(a['R'][0]>.10 and all(u[0]>=.05 and u[1]>0 for u in a['gains'].values()))
            out.append(dict(metric=tag,arm=k,R=a['R'][0],low=a['R'][1],high=a['R'][2],win=a.get('ok')))
        for g,r in enumerate(names(q)[:340:4]):
            def norm(a):return float(np.linalg.norm(flat(a)[g]))
            tab.append(dict(case=tag+'_'+str(g),family=r['family'],genus=r['genus'],zero=norm(t),
                **{k:norm(t-pred[k]) for k in ['main','embed','unsigned','givenK','shared','reverse','noPos']}))
    for j,fr in enumerate(FRAMES):
        for l,part in diag.items():
            for h,k in enumerate(['w','m']):
                def sub(t):return minus(one99(t[h]-part['prior'][h],j))
                block(k+str(l)+'_'+fr,sub(part['truth']),{a:sub(t) for a,t in part.items() if a not in ('truth','prior')},[])
        for key,(y,pred) in obs.items():
            for label,fn in [('species',early.minus_species),('double',dbl)]:
                def proj(y):return fn(one99(y,j))
                tag=key+'_'+fr+'_'+label
                block(tag,proj(y),{k:proj(v) for k,v in pred.items()},['unsigned','embed','read']+(['direct'] if key=='color' else []))
    return z,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
