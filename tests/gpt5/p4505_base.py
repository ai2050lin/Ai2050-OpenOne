"""P4505. Diagnose and control the source of the suffix in the P4504 experiment."""
from p4504_base import *
import p4504_base as prev04,p4504_suffix as sx,p4504_endpoint as ep,p4504_energy as power
import p4504_engine as en,p4504_fixed as ds,p4504_routes as rt
BASE=prev04.BASE.parent/'p4505'
REF05='fb526d28e11d7b274371c9e702988ee28f204ad1dd5602c88c1489e7a7efac99'
EX05=['p4504_'+k+'.py' for k in 'engine bank risk routes dose fixed identity suffix endpoint cancel energy verify complete'.split()]+['p4505_base.py']
FOUR=[23,24,26,27]
def plan05(entry,key,title,hyp,method,rule,settings,extra=(),gpu=False):
    plan,q,s=plan04(entry,key,title,hyp,method,rule,dict(parent04=REF05,**settings),EX05+list(extra),gpu)
    plan['title']=plan['title'].replace('P4504','P4505')
    tag='p4505-'+key
    plan['dataset'].update(id=tag,exposure='Known P4504 Qwen3 85 genera. Controlled correction. No fresh holdout.')
    plan['analysis']['method_version']=tag+'-v1'
    plan.update(objective=hyp,alternatives='后文来源错位、花果提示、词形、词数、名称和后文一致性、位置编码、头分工与舍入。')
    plan['acquisition']['capture'].update(boundary='Terminal B23-39, explicit suffix K and V donors by layer, fixed B25 mean, natural or fixed heads, B34 U9998, 11 color logits.')
    validate_plan(plan);return plan,q,s
def prior05():
    path=prev04.BASE/'complete.json'
    need(file_sha(path)==REF05,'manifest')
    z=read(path)
    need(file_sha(HERE/'p4504_complete.py')==z['script'] and file_sha(prev04.BASE/'audit.json')==z['core']
         and file_sha(HERE/'p4504_verify.py')==z['core_script'],'audit')
    prior04()
    for k,v in z['stages'].items():
        d=prev04.BASE/k/'local'
        need(file_sha(d/'index.json')==v['index'] and src.inventory(d)==read(d/'index.json')['files'] and
            file_sha(d.parent/'preflight.json')==v['receipt'] and file_sha(d.parent/'plan.json')==v['plan'],'input '+k)
def views05(data):
    for mode in ['native','tail32']:
        z=center(data[mode])
        for key,y in [('ten',ten(z)),('eleven',z)]:
            yield mode+'_'+key,y
def measure05(q,t,p,c):
    z=fit01(q,t,p,c)
    z['strong']=bool(z['R'][0]>.75 and z['R'][1]>.60 and z['gain'][0]>=.10 and z['gain'][1]>0)
    return z
def pairmean(x):
    return (x+x[np.arange(len(x))^2])*.5
def views2(t,j):
    t=one99(t,j);u=t[:,0]-t[:,1]
    return dict(both=t,before=t[:,0],after=t[:,1],single=u,common=pairmean(u),species=early.minus_species(u),double=dbl(u))
