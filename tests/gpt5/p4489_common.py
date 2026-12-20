"""P4489. Restrict inputs to the reviewed P4488 panel and registered local artifacts."""
import p4488_common as h,p4488_record as rec,p4488_aligned as al,p4488_factor as fact,p4488_anchor as anchor
from p4488_common import *
BASE=h.BASE.parent/'p4489'
REF='1e7e6d2172f8f046ff73c8dc4e26bd678548d0fa974b3e35b89c8d4dfa4acea5'
EX=h.EXTRA+['p4488_single.py','p4488_record.py','p4488_predict.py','p4488_aligned.py','p4488_read.py',
    'p4488_factor.py','p4488_reference.py','p4488_anchor.py','p4488_verify.py','p4489_common.py']
def protocol(entry,tag,title,hyp,method,rule,settings,extra=(),gpu=False):
    q=getgrid();q=dict(q,cases=both(q))
    plan,q,s=pair.init(entry,tag,title,hyp,method,rule,q,dict(parent88=REF,budget_mib=192,**settings),
          hist.SCRIPT+EX+list(extra),gpu,range(41),'Name spans through B28/H6 and B30/H5 V rows, terminal head and color')
    key='p4489-'+tag;plan['title']=plan['title'].replace('P4486','P4489')
    plan['analysis']['method_version']=key+'-v1'
    plan['dataset'].update(id=key,exposure='Same exposed P4488 set. 47 dev genera and 85 separate genera in disjoint families in two exposed forms. No new blind species.')
    plan.update(objective='物名各词片如何写入两组 V 参数行，经 O 列影响颜色。单题和同属个体差同时验收。',alternatives='词形与长度、主效应、残差幅度、强列、邻近行、共同部位、读出放大。')
    validate_plan(plan);return plan,q,s
def parent_check():
    need(file_sha(h.BASE/'audit.json')==REF,'P4488')
    for mod in [rec,al,fact,anchor]:
        need(file_sha(mod.D/'index.json')==read(h.BASE/'audit.json')['stages'][mod.ROOT.name]['index'] and
             src.inventory(mod.D)==read(mod.D/'index.json')['files'],'inventory')
    h.parent_check()
def slots(q):
    p,n=al.parts(q);keep=np.where(p==0)[0]
    rows=q['cases']
    def key(v):return tuple(v['ids'][:v['spans']['N'][-1]+1])
    lut={key(rows[j]):i for i,j in enumerate(keep)}
    ix=np.array([lut[key(v)] for v in rows])
    need(len(lut)==len(keep)==TOTAL//2 and np.array_equal(ix,np.tile(np.arange(len(keep)).reshape(-1,4),(1,2)).ravel()),'prefix')
    need(np.array_equal(n[keep][ix],n),'tokens')
    si,tok=np.where(np.arange(10)<n[keep,None])
    return keep,ix,si,tok
def inflate(x,q):
    keep,ix,si,tok=slots(q)
    y=np.zeros((len(keep),10,*x.shape[1:]),x.dtype);y[si,tok]=x
    return y[ix]
def packet(l,q):
    return al.weights(np.load(rec.D/f'head{l}.npz'),*al.parts(q))
def source(v,prior):
    w,pi,V,T,m,mt,Q=prior
    return np.einsum('ij,ijk->ik',w[:,0],v-T)*m[:,:1]
def actual(l,q):
    a=packet(l,q);return source(a[2],a)
def delta(x):return x[:,0]-x[:,1]
def stats(y,p,c,f):return dict(record=fitstat(y,p,c,f),interaction=fitstat(cross(y),cross(p),cross(c),f))
def projection(y,p,f):return dict(record=align(p,y,f),interaction=align(cross(p),cross(y),f))
