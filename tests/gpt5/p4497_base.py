"""P4497. Use P4496's original experiments only as external scoring targets."""
from p4496_base import *
import p4496_base as prev96,p4496_product as pr,p4496_finite2 as ft,p4496_record as stage,p4496_switch as sw,p4496_risk as ri
BASE=prev96.BASE.parent/'p4497'
REF97='586a57dac8807a6e981b2b79ce7d05ab76bd38a1b8c96fd08dbf533950fe3414'
EX97=['p4496_'+k+'.py' for k in 'base energy field finite record finite2 product switch risk verify'.split()]+['p4497_base.py']
def plan97(entry,key,title,hyp,method,rule,settings,extra=(),gpu=False):
    plan,q,s=plan96(entry,key,title,hyp,method,rule,dict(parent96=REF97,**settings),EX97+list(extra),gpu)
    plan['title']=plan['title'].replace('P4496','P4497')
    tag='p4497-'+key
    plan['dataset'].update(id=tag,exposure='P4496 known paired species and outcomes. 85 genera, 44 families, 2 frames. No new blind data.')
    plan['analysis']['method_version']=tag+'-v1'
    plan.update(objective=hyp,alternatives='舍入、剂量、单纯增益、错位、词形、归一化、门乘积和注意力的替代解释。')
    validate_plan(plan)
    return plan,q,s
def prior97():
    need(file_sha(prev96.BASE/'audit.json')==REF97,'P4496')
    z=read(prev96.BASE/'audit.json')
    need(z['script']==file_sha(HERE/'p4496_verify.py'),'audit')
    prior96()
    for k,v in z['stages'].items():
        d=prev96.BASE/k/'local'
        need(file_sha(d/'index.json')==v['index'] and src.inventory(d)==read(d/'index.json')['files'] and
             file_sha(d.parent/'preflight.json')==v['receipt'],'prior '+k)
