"""Predict within-name attention and mass without the target's late query or key."""
from p4498_base import *
import p4498_token as tk,p4498_aligned as ag
ROOT=BASE/'read';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='aa15a5f7bf40bda1eb8d367ebd83a4cd5029010f7bf1304190174fd0c12ba960'
def prior():tk.prior();checkmod(tk,PAR)
def design():
    return plan98(__file__,'read','只用物名词片、部位和开发先验，能否同时预报读取权重与 V',
      '逐词片预报相对权重后，从 B11 出发可以在不借本题后层注意力的情况下解释颜色读取的个体差。',
      '用已采集中早期状态，分花果拟合名称内部对数相对权重和名称总量。用旧卡其他科拟合，不用被测问题的实际 QK。',
      'Exploratory after token. Per-head, per-part fixed developer prior probability for each name '
      'length, plus centered log probability ratio to prior as response, log total mass ratio averaged '
      'over token forecasts, cap mass at one. Same card-only family-excluded ridge .25. Use all '
      'token outputs from P4498 product, unsigned, down, embedding. Predict actual D=mass*sum w(V-T) '
      'from given part and name only, contrast species within genus and double difference over parts. '
      'Also predict probability squared error over full name vs prior and held query score via true '
      'clean J (diagnostic only). Compare own estimated weighting vs prior, keeping developer mass '
      'or replacing mass alone, oracle V, reverse and other name. Require primary signed D R>.1 '
      'and gain>=.05 lower>0 over own V with developer weighting, embedding and unsigned both tasks, '
      'both forms. Require within probability R>.10 both forms each head vs prior. No implied '
      'prediction from the embedding alone. Exposed old species. 4000 draws seed4475 CPU 900s 72MiB.',
      dict(token_parent=PAR),['p4498_token.py','p4498_signed.py','p4498_aligned.py','p4498_bridge.py','p4494_verify.py'])
def build(q,log):
    n,tok,f,y=tk.inputs(q)
    rows=np.where(np.arange(1360)%8<4)[0]
    actual=[];dev=[];mass=[];prior=[]
    for l in HEAD:
        w,pi,v,T,m,m0,Q=packet(l,q)
        def bothparts(x):return np.stack([x[DEV+rows,0],x[DEV+rows+4,0]],1)
        actual.append(bothparts(w));dev.append(bothparts(pi))
        mass.append(bothparts(m));prior.append(bothparts(m0))
    # prefix x part x head x token
    actual=np.stack(actual,2);dev=np.stack(dev,2)
    mass=np.stack(mass,2);prior=np.stack(prior,2)
    ok=np.arange(10)<n[:,None];mask=ok[:,None,None,:]
    need(mass.min()>0 and prior.min()>0 and np.array_equal(actual>0,np.broadcast_to(mask,actual.shape)),'mass')
    logit=np.log(np.where(mask,actual,1)/np.where(mask,dev,1))
    logit=(logit-logit.sum(-1,keepdims=True)/n[:,None,None,None])*mask
    bag=np.log(mass/prior)
    a=np.concatenate([logit.transpose(0,3,1,2)[ok],np.repeat(bag,n,axis=0)],2).reshape(len(f)*2,-1)
    out=dict(dev=dev,m0=prior,real=actual,m=mass)
    for j,(key,x) in enumerate(tk.features(tok)):
        W,_=tk.solver(x,f)
        vals=(W@a[:len(f)]).reshape(-1,2,4)
        z=np.zeros((len(n),10,2,4));z[ok]=vals
        u=z.transpose(0,2,3,1)
        score=u[:,:,:2]
        weights=dev*np.exp(score-np.max(score,-1,keepdims=True))
        out['w_'+key]=weights/weights.sum(-1,keepdims=True)
        out['m_'+key]=np.minimum(1.,prior*np.exp(u[:,:,2:].sum(-1)/n[:,None,None]))
        log(key,j+1,4)
    return out
@threadpool_limits.wrap(limits=4)
def run(q,s):
    pred=build(q,cpu_log(D))
    np.savez(D/'selectors.npz',**pred)
    save(D/'source.json',dict(grid=digest(q),token_parent=PAR))
def compose(q,d):
    n,tok,f,y=tk.inputs(q);ix=panel(q)[0]
    a=np.arange(1360);p=(a//4)%2
    T=np.concatenate([packet(l,q)[3][DEV:] for l in HEAD],axis=-1).reshape(1360,10,2,128)
    def mix(z,w,m):
        need(np.isfinite(w).all() and np.isfinite(m).all() and np.allclose(w.sum(-1),1),'weights')
        return (np.einsum('nht,nthk->nhk',w[ix,p],z[ix]-T)*m[ix,p,:,None]).reshape(1360,256)
    estimates=dict(np.load(tk.D/'token.npz'))
    out={}
    for k,x in dict(estimates,true=y).items():
        z=np.zeros((680,10,2,128))
        z[np.arange(10)<n[:,None]]=x.reshape(-1,2,128)
        if k!='true':out[k]=mix(z,d['w_'+k],d['m_'+k])
        if k in ['product','true']:
            w=d['w_product'];m=d['m_product']
            out[k+'Prior']=mix(z,d['dev'],d['m0'])
            out[k+'Mass']=mix(z,d['dev'],m)
            out[k+'Weights']=mix(z,w,d['m0'])
            out[k+'Given']=mix(z,d['real'],d['m'])
            if k=='true':out['givenV']=mix(z,w,m)
            else:
                rev=np.maximum(n[:,None]-1-np.arange(10),0)
                out['reverse']=mix(z[np.arange(680)[:,None],rev],w,m)
                out['embedRead']=mix(z,d['w_embed'],d['m_embed'])
                # Each alias retains its own values and weighting; the output is transferred as a whole.
                out['alias']=out[k][a^1]
    return out

@threadpool_limits.wrap(limits=4)
def score(q,s,first):
    d=dict(np.load(D/'selectors.npz'))
    if not first:
        again=build(q,lambda *a:None)
        need(all(np.array_equal(w,d[k]) for k,w in again.items()),'replay')
    obs,_,_=ag.targets(q)
    pred=compose(q,d)
    need(np.allclose(ag.splitdiff(pred['trueGiven']),obs['head'],atol=1e-9),'baseline')
    J=ft.fixedJ();f=fam(q);z={};tab=[];out=[]
    ref=read(tk.D/'conclusion.json')
    def calc(tag,y,estim,base=None):
        a=z[tag]={}
        for k,v in estim.items():
            r=a[k]=fitstat(y,v,np.zeros_like(y),f)
            if k=='product':
                if base:
                    r['gains']={c:fitstat(y,v,estim[c],f)['gain'] for c in base}
                    r['joint']=bool(r['R'][0]>.1 and all(u[0]>=.05 and u[1]>0 for u in r['gains'].values()))
                else:r['joint']=bool(r['R'][0]>.1)
            if k in ('productPrior','productGiven'):
                key='product_dev' if k=='productPrior' else 'product_own'
                need(abs(r['R'][0]-ref[tag][key]['R'][0])<1e-7,'token comparison')
            out.append(dict(target=tag,arm=k,R=r['R'][0],low=r['R'][1],high=r['R'][2],win=r.get('joint')))
        for g,u in enumerate(names(q)[:340:4]):
            def norm(v):return float(np.linalg.norm(v.reshape(85,-1)[g]))
            tab.append(dict(case=tag+'_'+str(g),family=u['family'],genus=u['genus'],zero=norm(y),
                **{k:norm(y-estim[k]) for k in tk.METHODS}))
    for mode in ['head','color']:
        x={k:ag.splitdiff(v if mode=='head' else J(v)) for k,v in pred.items()}
        for j,fr in enumerate(FRAMES):
            for metric in ['single','interaction']:
                def take(v):return v[j] if metric=='single' else v[j,:,:,0]-v[j,:,:,1]
                calc(mode+'_'+fr+'_'+metric,take(obs[mode]),{k:take(v) for k,v in x.items()},
                     ['productPrior','unsigned','embed'])
    for j,fr in enumerate(FRAMES):
        for h,l in enumerate(HEAD):
            for label,target,base in [('w','real','dev'),('m','m','m0')]:
                def rel(k):return (d[k]-d[base])[340*j:340*(j+1),:,h]
                calc(label+'_'+fr+'_'+str(l),rel(target),{k:rel(label+'_'+k) for k in tk.METHODS})
    return z,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
