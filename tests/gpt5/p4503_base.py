"""P4503, local-only continuation of the five-block factorial intervention."""
from p4502_base import *
import p4502_base as prev02,p4502_keys as keys,p4502_network as nw
BASE=prev02.BASE.parent/'p4503'
REF03='071d6f988ade661fedebe42ba548fb4b829408bef2b7afd6d86d411e5b37ccfe'
EX03=['p4502_'+k+'.py' for k in 'warning stability routes channel network block transfer white windows keys verify complete'.split()]+['p4503_base.py']
def plan03(entry,key,title,hyp,method,rule,settings,extra=(),gpu=False):
    plan,q,s=plan02(entry,key,title,hyp,method,rule,dict(parent02=REF03,**settings),EX03+list(extra),gpu)
    plan['title']=plan['title'].replace('P4502','P4503')
    tag='p4503-'+key
    plan['dataset'].update(id=tag,exposure='Same 47 development genera and 85 exposed evaluation genera. No new holdout.')
    plan['analysis']['method_version']=tag+'-v1'
    plan.update(objective=hyp,alternatives='词形、部位词后的重编码、共享值头、剂量、B25 之外的背景、纯白色偏移和后续非线性。')
    plan['acquisition']['capture'].update(targets=['B25/H'+str(i) for i in range(40)]+['B28/H6','B30/H5','B34/U9998'],boundary='B25 last position, 8 KV groups and 40 query heads, natural vs same pooled decrement. No weight write.')
    validate_plan(plan);return plan,q,s
def prior03():
    path=prev02.BASE/'complete.json'
    need(file_sha(path)==REF03,'P4502')
    z=read(path)
    need(file_sha(HERE/'p4502_complete.py')==z['script'] and file_sha(prev02.BASE/'audit.json')==z['core'] and
         file_sha(HERE/'p4502_verify.py')==z['core_script'],'verify')
    prior02()
    for k,v in z['stages'].items():
        d=prev02.BASE/k/'local'
        need(file_sha(d/'index.json')==v['index'] and src.inventory(d)==read(d/'index.json')['files'] and
            file_sha(d.parent/'preflight.json')==v['receipt'] and file_sha(d.parent/'plan.json')==v['plan'],'input '+k)
def strata(q):
    rows=q['cases'];n=len(rows);ix=np.arange(n)^4
    pos=[]
    for r,j in zip(rows,ix):
        b=rows[j];p=r['spans']['P']
        need(r['noun']==b['noun'] and r['code']==b['code'] and r['field']!=b['field'] and
             len(r['ids'])==len(b['ids']) and [i for i,(v,w) in enumerate(zip(r['ids'],b['ids'])) if v!=w]==p
             and len(p)==1 and p[0]<len(r['ids'])-1,'part only')
        pos.append(64-len(r['ids'])+p[0])
    need(not {r['family'] for r in rows[:DEV]}&{r['family'] for r in rows[DEV:]},'families')
    return np.array(pos)
def effects03(x):
    a,b=np.split(x,2,axis=1)
    return a-b
def anchors03(mode,space='ten'):
    z=np.load(keys.D/'scores.npz')[mode];c=center(z)
    return effects03(ten(c) if space=='ten' else c)
def views03(z):
    for mode in ['native','tail32']:
        x=center(z[mode])
        for label,v in [('ten',ten(x)),('eleven',x)]:
            yield mode,label,effects03(v)
def panels03(x):
    for j,fr in enumerate(FRAMES):
        for tag in ['part','double']:
            yield fr+'_'+tag,np.moveaxis(segment(x,j,tag),-2,1)
def passed03(z):
    return bool(z['R'][0]>.5 and z['signed'][1]>.5 and z['gain'][0]>=.10 and z['gain'][1]>0)
