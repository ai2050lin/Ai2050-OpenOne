"""Risk, rejection and linked-family controls, frozen before opening new effect arms."""
import p4486_pair as pair,p4486_tangent as tan,p4486_effect as eff
from p4486_pair import *
ROOT=BASE/'risk';D=ROOT/'local';PF=ROOT/'preflight.json'
def design():
    return init(__file__,'risk','预报首选变化与同属误认，按共同科复核',
       '预报未扰动首二名差在干预后的变化，可改善改变首选的风险排序，并提前拒绝不可靠的异名方向。',
       '两名称、两部位成组，比较自然首二名差、局部传递、直连和拼写，异色和同色在共同科内分别算。',
       'No training. Before opening, freeze receiver clean top two token margins only. Primary risk any '
       'change in unique first hue assignment (include unclassified), donor full true. Rank by negative '
       'predicted margin, compare negative clean margin and direct. Require +.05 AUC and paired family '
       'lower>0 vs both on same and family-overlap panels >=20 events each. Also wrong, centered, local '
       'and exact token changes. Refuse when forecast margin<=0, record coverage, errors. Predict assignment '
       'of actual +/- alias response to +/- original by inner product of two precomputed derivatives; '
       'reject if cosine<.2. Compare against no abstention, lexical, raw. Equal family contrast on intersection '
       'of two panels uses mean projected ratio within family, not per-item independent. Not editing. CPU 600s.',
       build(),dict(parent=eff.PAR,protocol=file_sha(eff.ROOT/'plan.json'),locked=file_sha(tan.D/'pred.npz')),
       ['p4486_pair.py','p4486_tangent.py','p4486_effect.py'])
def prior():
    b.prior(eff);b.prior(tan);b.prior(pair)
def auc(y,s,f):
    # Exact Mann-Whitney comparisons by true family and false family. Counts are resampled jointly.
    _,ix=np.unique(f,return_inverse=True);k=ix.max()+1
    if min(y.sum(),(~y).sum())==0:return None
    d=s[y,None]-s[~y];w=(1+np.sign(d))/2
    a=np.eye(k)[ix]
    mat=a[y].T@w@a[~y];den=a[y].sum(0)[:,None]*a[~y].sum(0)[None,:]
    draws=np.random.default_rng(4475).integers(k,size=(4000,k));m=np.eye(k)[draws].sum(1)
    it=lambda z:((m@z)*m).sum(1)
    v=it(den);p=it(mat)/np.where(v>0,v,np.nan)
    return np.r_[mat.sum()/den.sum(),p]
def pack(t):return [float(t[0]),*np.nanquantile(t[1:],[.025,.975]).tolist()]

def forecast(a,k,key):
    readout=lambda s:a[key][tan.DIR.index(s)]
    if k in ['full','false','cut','center']:return readout(k)
    if k=='small+':return .25*readout('alias')
    return readout('center')+(1 if k[-1]=='+' else -1)*readout(k[:-1])
def run(q,s):
    log=logger(D,600);log('link',0,1)
    save(D/'checks.json',dict(parent=file_sha(eff.D/'index.json'),questions=digest(q)));log('done',1,1)
def risk(pick,x,order,a,k,f):
    j=eff.idx(k);margin=x[:,0,13]-x[:,0,14]
    y=pick[:,0]!=pick[:,j]
    dyn=-(margin+forecast(a,k,'dy')[order,-1]);lin=-(margin+forecast(a,k,'linear')[order,-1])
    g=np.repeat(f,8);accept=dyn<0
    result=dict(n=len(y),events=int(y.sum()),accepted=int(accept.sum()),mistakes=int((y&accept).sum()),
        ties=int((margin==0).sum()),token=int((x[:,0,11]!=x[:,j,11]).sum()),passed=False)
    if y.sum()==0 or (~y).sum()==0:return result
    values={name:auc(y,v,g) for name,v in [('margin',-margin),('dynamic',dyn),('direct',lin)]}
    gains={n:pack(values['dynamic']-values[n]) for n in ['margin','direct']}
    result.update(aucs={z:pack(v) for z,v in values.items()},gain=gains,
        passed=bool(y.sum()>=20 and all(v[0]>.05 and v[1]>0 for v in gains.values())))
    return result

def dot(x,y):return (x*y).sum(1)
def angle(x,y):return dot(unit(x),unit(y))
def linked(f,old,ref,x,y):
    F=sorted(set(f[132:]));out={}
    for tag,p,q in [('old',old,ref),('centered',x,y)]:
        groups=[]
        for sl in [SPLITS['overlap'],SPLITS['same']]:
            means=[]
            for name in F:
                selection=np.flatnonzero(f[sl]==name)+sl.start
                need(len(selection)>0,'family')
                v=q[selection];u=p[selection];means.append(float((u*v).sum()/max((v*v).sum(),1e-14)))
            groups.append(np.array(means))
        a,b=groups
        out[tag]=dict(families=len(F),different=float(a.mean()),same=float(b.mean()),
          delta=ratio(a-b,np.ones(len(F)),np.array(F)),positive=int((a>b).sum()))
    return out
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    a=dict(np.load(tan.D/'pred.npz'));raw=np.load(eff.D/'scores.npy')
    pick=b.color(raw.reshape(-1,16),q).reshape(N,eff.L)
    f=families(q);rep={};rows=[];stats=[];y=center(raw)
    g=lambda v:v.reshape(170,-1)
    own=g(eff.half(y,'own'));alt=g(eff.half(y,'alias'))
    real=angle(own,alt)
    dy=lambda k:g(a['dy'][tan.DIR.index(k),:,:11].astype(float))
    pred=angle(dy('own'),dy('alias'))
    terms=tan.signals(tan.get_terms(tan.D))
    v=lambda k:g(terms[tan.DIR.index(k)])
    act=angle(v('own'),v('alias'))
    form=np.load(pair.D/'locked.npz')['spelling']
    stats0={'derivative':pred,'raw':act,'spelling':form,'constant':np.ones(170)}
    old=eff.paircontrast(eff.half(y,'full')*2);ref=eff.paircontrast(y[:,0]-y[:,2])
    rep['linked']=linked(f,old,ref,alt,own)
    for k,sl in SPLITS.items():
        ix=slice(8*sl.start,8*sl.stop)
        t={u:risk(pick[ix],raw[ix],ix,a,u,f[sl]) for u in ['full','false','center','alias+','alias-','small+','cut']}
        select=pred[sl]>=.2
        r0={z:ratio(wins(v0[sl]*real[sl]),np.ones(len(f[sl])),f[sl]) for z,v0 in stats0.items()}
        rep[k]=dict(risk=t,predict=r0,accepted=int(select.sum()),errors=int(((real[sl]<=0)&select).sum()))
        for u,v0 in t.items():
            auc0=v0.get('aucs',{})
            stats.append(dict(panel=k,arm=u,n=v0['n'],change=v0['events'],accept=v0['accepted'],missed=v0['mistakes'],
                  margin=auc0.get('margin',[None])[0],dynamic=auc0.get('dynamic',[None])[0],direct=auc0.get('direct',[None])[0]))
    rep['passed']=all(rep[k]['risk']['full']['passed'] for k in ['same','overlap'])
    for j,v0 in enumerate(f):
        rows.append(dict(genus=q['cases'][j*8]['genus'],family=v0,cos=float(real[j]),pred=float(pred[j]),
            raw=float(act[j]),spelling=float(form[j]),accept=bool(pred[j]>=.2)))
    return rep,rows,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
