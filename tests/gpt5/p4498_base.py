"""P4498. Same plant grid. No prior estimated values used as new observations."""
from p4497_base import *
import p4497_base as prev97,p4497_forecast as sel,p4497_native as nm,p4497_identity as identity97
import p4488_common as wide,p4489_small as small
from unittest.mock import patch
BASE=prev97.BASE.parent/'p4498'
REF98='527e014365d533bba755b084234f642ad62f294928fe477511288099ae6c7519'
EX98=['p4497_'+k+'.py' for k in 'base precision pool forecast dense native transfer identity verify'.split()]+['p4498_base.py']
def plan98(entry,key,title,hyp,method,rule,settings,extra=(),gpu=False,large=False):
    init=small.pair.init
    def adjust(entry,tag,title,hyp,method,rule,q,s,*a,**kwargs):
        return init(entry,tag,title,hyp,method,rule,q,dict(s,budget_mib=192 if large else 72),*a,**kwargs)
    with patch.object(small.pair,'init',adjust):
        plan,q,s=plan97(entry,key,title,hyp,method,rule,dict(parent97=REF98,**settings),EX98+list(extra),gpu)
    plan['title']=plan['title'].replace('P4497','P4498')
    tag='p4498-'+key
    plan['dataset'].update(id=tag,exposure='P4497 exposed 85 same flower pairs, 44 families, two names per plant, two forms. No novel species.')
    plan['analysis']['method_version']=tag+'-v1'
    plan.update(objective=hyp,alternatives='词形与长度、属内共享信号、作用幅度、真实身份、BF16 数值误差、候选错位及末段读取。')
    plan['acquisition']['capture'].update(targets=['B28/H6','B30/H5'],boundary='B11 full name-span MLP products and down projection, B28 and B30 values, terminal color')
    validate_plan(plan)
    return plan,q,s
def prior98():
    need(file_sha(prev97.BASE/'audit.json')==REF98,'P4497')
    z=read(prev97.BASE/'audit.json')
    need(z['script']==file_sha(HERE/'p4497_verify.py'),'audit')
    prior97()
    for k,v in z['stages'].items():
        d=prev97.BASE/k/'local'
        need(file_sha(d/'index.json')==v['index'] and src.inventory(d)==read(d/'index.json')['files'] and
             file_sha(d.parent/'preflight.json')==v['receipt'],'prior '+k)
def unit0(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-15)
def pool98(x,sizes):
    return np.add.reduceat(x,sizes.cumsum()-sizes,axis=0)/sizes[:,None]
def flatnames(q):
    rows=names(q);ix,n,_=panel(q)
    tok=[tuple(v['ids'][j] for j in v['spans']['N']) for v in rows]
    need(tok[:340]==tok[340:] and np.array_equal(list(map(len,tok)),n),'identity')
    need(all(rows[i]['taxon']==rows[i^1]['taxon']!=rows[i^2]['taxon'] and rows[i]['genus']==rows[i^2]['genus'] for i in range(680)),'pair order')
    return rows,ix,n,tok
def cluster(q,names4):
    return ratio(names4.reshape(85,-1).mean(1),np.ones(85),fam(q))
def bank98(q):
    rows,ix,n,tok=flatnames(q)
    def grams(v):
        s='#'+v['noun'].casefold()+'#'
        return set(s[i:i+3] for i in range(len(s)-2))
    def bag(sets):
        lut={k:i for i,k in enumerate(sorted(set.union(*sets)))}
        z=np.zeros((680,len(lut)))
        for j,a in enumerate(sets):z[j,[lut[k] for k in a]]=1
        return unit0(z)
    word=bag([grams(r) for r in rows]);token=bag([set(v) for v in tok])
    end=bag([{v[-1]} for v in tok])
    lexical=(word@word.T+token@token.T+end@end.T+np.exp(-np.abs(n[:,None]-n[None,:])))/4
    old=np.load(fresh.D/'embeddings.npz')
    lookup=dict(zip(old['keys'],f64(old['vectors'])))
    embed=np.array([np.mean([lookup[i] for i in seq],axis=0) for seq in tok])
    return dict(spell=word,embed=embed),lexical
def normframe(x,q):
    # One nuisance center per name type, per wording, estimated only on other families.
    x=unit0(x.astype(float));f=fam(q).repeat(4)
    a=np.arange(340)
    ok=(f[:,None]!=f[None,:])&(a[:,None]%2==a[None,:]%2)
    W=ok/ok.sum(1,keepdims=True)
    return np.vstack([unit0(z-W@z) for z in np.split(x,2)])
def margin(x):
    a=np.arange(680)
    return np.sum(x*(x[a^1]-x[a^3]),axis=-1)
def win98(x):
    return .5+.5*np.sign(x)
