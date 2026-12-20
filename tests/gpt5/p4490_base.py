"""P4490 local provenance and shared analysis for the two-name colour panel."""
from p4489_small import *
import p4489_small as previous,p4489_rank as rank,p4489_effect as effect
import p4489_identity as identity,p4489_upstream as upstream,p4489_symmetric as sym,p4489_balanced as balanced
BASE=previous.BASE.parent/'p4490'
REF90='eccbf62e2a61c76bd05241218faa9caf5502357a85d8af8a4ea3030f415fc170'
PLUS=['p4489_rank.py','p4489_effect.py','p4489_identity.py','p4489_upstream.py',
      'p4489_symmetric.py','p4489_balanced.py','p4489_verify.py','p4490_base.py']
def plan90(entry,key,title,hyp,method,rule,settings,extra=(),gpu=False):
    plan,q,s=previous.protocol(entry,key,title,hyp,method,rule,dict(parent89=REF90,**settings),PLUS+list(extra),gpu)
    plan['title']=plan['title'].replace('P4489','P4490')
    k='p4490-'+key
    plan['dataset'].update(id=k,exposure='Same P4489 records, 47 dev genera, 85 exposed same-colour genera, 44 evaluation families. No blind sample.')
    plan['analysis']['method_version']=k+'-v1'
    plan.update(objective=hyp,alternatives='词片与拼写、属内共同量、归一化、舍入、非线性、微扰的非特异响应、后续抵消和读出。')
    validate_plan(plan)
    return plan,q,s
def prior90():
    need(file_sha(previous.BASE/'audit.json')==REF90,'P4489')
    a=read(previous.BASE/'audit.json')
    need(a['script']==file_sha(HERE/'p4489_verify.py'),'validation')
    balanced.prior()
    for mod in (identity,balanced):
        checkmod(mod,a['stages'][mod.ROOT.name]['index'])
def energy(v):return (flat(v)**2).sum(1)
def scal(a,b0):return (flat(a)*flat(b0)).sum(1)
def contract(q):
    p=slots(q);k,ix,si,t=p
    rows=[q['cases'][i] for i in k]
    need(len(rows)==868 and len(si)==4926,'prefix count')
    for i,row in enumerate(rows):
        need(row['field']=='flower' and row['name']==('taxon' if i%2==0 else 'common') and
             rows[i^1]['taxon']==row['taxon']!=rows[i^2]['taxon'] and rows[i^2]['genus']==row['genus'],'order')
    for j in range(340):
        u,v=rows[j+188],rows[j+528]
        need(u['noun']==v['noun'] and u['family']==v['family'] and u['taxon']==v['taxon'],'frame')
    need(not {r['family'] for r in rows[:188]}&{r['family'] for r in rows[188:]},'family leakage')
    return p,rows
def paired_rows(i):
    return slice(188+340*i,528+340*i)
FRAMES=['card','profile']
