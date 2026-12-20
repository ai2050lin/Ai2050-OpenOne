"""Distinguish shared attention from the within-name flower-fruit difference. Withhold the terminal J."""
from p4498_base import *
import p4498_read as rd,p4498_token as tk,p4498_aligned as ag
ROOT=BASE/'split';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='4e73f851cc33d625587fd55d9c9cebc2ca235edb0adddd12c0f71a35296f90f8'
def prior():rd.prior();checkmod(rd,PAR)
def design():
    return plan98(__file__,'split','拆开共用注意力和花果差异，去掉本题末段导数后是否仍能预报十色效应',
      'B11 对物名权重的预报主要来自花果共用成分，去掉本题真实末段导数后，颜色交互可能远弱于条件预报。',
      '锁定 read 的估计。只改评估和对照。分开两部位均值、差值与名称总量。开发集按部位平均导数，不取本题导数。',
      'After read, exposed data. Relative R vs developer prior for probability and mass mean and '
      'flower-minus-fruit differences for each head, both forms. Signed product vs unsigned, '
      'embedding, down. Shared advantage requires Rmean-Rdiff>.20 and family lower>0. '
      'For species x part D cross predicted vs observed w,m,V (8 cells), plus neutralize or reverse '
      'part contrast at within-name probabilities or mass, never altering dev T. All true inputs '
      'marked diagnostic. Color target P4488 replace V, centered non-white. No-J-input main uses '
      'developer-only per part mean Jacobian. Compare fully predicted color vs unsigned, embedding, '
      'down, V-only + developer priors, and true J diagnostic. Need R>.1 signed, advantage .05 '
      'lower>0 over priors, unsigned and embedding in both forms. No target answer as predictor. '
      'No tuning. Same 4000 family resamples seed4475, CPU900s 72MiB.',
      dict(read_parent=PAR),['p4498_read.py','p4498_token.py','p4498_aligned.py','p4498_bridge.py','p4498_signed.py','p4494_verify.py'])
def run(q,s):save(D/'source.json',dict(grid=digest(q),parent=PAR))

def compose(q,d):
    n,tok,f,y=tk.inputs(q);ix=panel(q)[0]
    per=np.arange(1360)//4%2
    T=np.concatenate([packet(l,q)[3][DEV:] for l in HEAD],-1).reshape(1360,10,2,128)
    def pack(x):
        z=np.zeros((680,10,2,128))
        z[np.arange(10)<n[:,None]]=x.reshape(-1,2,128)
        return z
    def mix(z,w,m):
        return np.sum((z[ix]-T)*(m[ix,per,:,None]*w[ix,per]).transpose(0,2,1)[:,:,:,None],axis=1).reshape(1360,-1)
    V=pack(np.load(tk.D/'token.npz')['product'])
    W=d['w_product'];M=d['m_product']
    out=rd.compose(q,d)
    for a,v in zip('01',[V,pack(y)]):
        for b,w in zip('01',[W,d['real']]):
            for c,m in zip('01',[M,d['m']]):
                out['trueVwm'+a+b+c]=mix(v,w,m)
        for label,fn in [('flat',lambda x:np.broadcast_to(x.mean(1,keepdims=True),x.shape)),('swap',lambda x:x[:,::-1])]:
            out['V'+a+label+'W']=mix(v,fn(W),M)
            out['V'+a+label+'M']=mix(v,W,fn(M))
    for k,code in [('product','000'),('givenV','100'),('productGiven','011'),('trueGiven','111')]:
        need(np.allclose(out['trueVwm'+code],out[k],rtol=1e-9,atol=1e-10),'reduction')
    return out
def difference(f,a,b):
    _,ix=np.unique(f,return_inverse=True)
    groups=np.random.default_rng(4475).integers(ix.max()+1,size=(4000,ix.max()+1))
    def stats(info):
        y,p=info
        err=np.bincount(ix,weights=np.sum((y-p)**2,1))
        total=np.bincount(ix,weights=np.sum(y*y,1))
        return 1.-err.sum()/total.sum(),1.-err[groups].sum(1)/total[groups].sum(1)
    u,x=stats(a);v,y=stats(b)
    return [float(u-v),*np.quantile(x-y,[.025,.975]).tolist()]
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    d=dict(np.load(rd.D/'selectors.npz'));f=fam(q)
    log('compose',0,4)
    pred=compose(q,d);obs,_,_=ag.targets(q)
    J0=np.load(ft.rev.D/'full.npy')[:DEV].astype(float)
    need(len(J0)==376 and np.isfinite(J0).all(),'dev J')
    # Part index is known from the prompt, no late-state features.
    parts=np.arange(DEV)//4%2
    J=np.stack([J0[parts==i].mean(0) for i in range(2)])[np.arange(1360)//4%2]
    def apply(v):return ten((J@v[:,:,None])[...,0])
    out=[];tab=[];z={}
    def calc(tag,y,preds,controls=None):
        block=z[tag]={}
        for k,v in preds.items():
            r=block[k]=fitstat(y,v,np.zeros_like(y),f)
            if k=='product' and controls:
                r['gains']={c:fitstat(y,v,preds[c],f)['gain'] for c in controls}
                r['joint']=bool(r['R'][0]>.10 and all(g[0]>=.05 and g[1]>0 for g in r['gains'].values()))
            out.append(dict(metric=tag,arm=k,R=r['R'][0],low=r['R'][1],high=r['R'][2],win=r.get('joint')))
        for g,row in enumerate(names(q)[:340:4]):
            tab.append(dict(case=tag+'_'+str(g),genus=row['genus'],family=row['family'],
                zero=float(np.linalg.norm(y[g])),**{k:float(np.linalg.norm(y[g]-preds[k][g])) for k in tk.METHODS}))
    log('contrast',1,4)
    for j,fr in enumerate(FRAMES):
        for h,l in enumerate(HEAD):
            for label,target,base in [('w','real','dev'),('m','m','m0')]:
                stats=[]
                for mode in ['mean','diff']:
                    def take(k):
                        a=(d[k]-d[base])[340*j:340*(j+1),:,h]
                        return (a.mean(1) if mode=='mean' else a[:,0]-a[:,1]).reshape(85,-1)
                    tag=label+'_'+fr+'_'+str(l)+'_'+mode
                    pred0={k:take(label+'_'+k) for k in tk.METHODS}
                    calc(tag,take(target),pred0)
                    stats.append((take(target),pred0['product']))
                gain=difference(f,*stats)
                z[tag]['product'].update(sharedAdvantage=gain,shared=bool(gain[0]>.20 and gain[1]>0))
        def pair(x):return (x[j,:,:,0]-x[j,:,:,1]).reshape(85,-1)
        for mode in ['head','color']:
            y=pair(obs[mode])
            x={k:pair(ag.splitdiff(p if mode=='head' else apply(p))) for k,p in pred.items()}
            if mode=='color':x['trueJ']=pair(ag.splitdiff(ft.fixedJ()(pred['product'])))
            tag=mode+'_'+fr
            calc(tag,y,x,['unsigned','embed','productPrior'])
            prev=read(rd.D/'conclusion.json')[tag+'_interaction']['product']['R'][0]
            need(abs(z[tag]['trueJ' if mode=='color' else 'product']['R'][0]-prev)<1e-8,'read parity')
        log(fr,j+2,4)
    log('complete',4,4)
    return z,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
