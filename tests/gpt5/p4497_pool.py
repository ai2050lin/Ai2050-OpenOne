"""Count usable entities and upper bounds before attributing a mechanism to new families."""
from p4497_base import *
from collections import defaultdict
ROOT=BASE/'pool';D=ROOT/'local';PF=ROOT/'preflight.json'
INP=['p4476/inventory/local/pool.json']+['p'+x+'/local/questions.json' for x in ['4476/natural','4477/natural','4478/fresh']]
def path(k):return BASE.parent/k
def prior():
    prior97()
    for k in INP:need(read(path(k).with_name('index.json'))['files'][path(k).name]==file_sha(path(k)),k)
def design():
    plan,q,s=plan97(__file__,'pool','未用科的花果双参考与多个同花色近邻够不够',
       'P4476 经过名称核验的本地候选在排除已测科后仍足以完成多近邻、跨名称的颜色测试。',
       '只查材料，按来源字段数、花果是否异色、属内同花色配组三种约束给出上限。保留未满足条件的原因。',
       'No model. Audit P4476 pool (USDA dual names, KO, NHM direct, NCSU). Filter prior new, '
       'exclude aliases of P4476/77/78 and members, compare all families, excluding P4496 families '
       'and excluding entire P4476..78 families as well. Count same-flower genera with 2 or 3 distinct '
       'species, distinct flower and fruit per species, any evidence vs >=2 named fields on both. '
       'At least 20 genera and 10 families with triples and >=2 per organ needed before confirmatory '
       'expansion. This is only a feasibility floor. Also report any reference, no fruit, different-family '
       'and genus relaxations. Labels not independent. No guarantee of novel species outside named history. '
       'No selection on model responses, no use of unverified fruit as truth. CPU 900s 72MiB.',
       dict(files={k:file_sha(path(k)) for k in INP}))
    plan['acquisition']['capture'].update(layers=[0],targets=[],boundary='Historical material inventory only')
    plan['dataset'].update(exposure='P4476 inventory upper bounds. Exposed metadata. No new model results.')
    validate_plan(plan);return plan,q,s
def run(q,s):save(D/'source.json',dict(files=s['files'],grid=digest(q)))
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    log('origins',0,3)
    pool=read(path(INP[0]));old=[x for k in INP[1:] for x in read(path(k))['cases']]
    tax={v['taxon'] for v in old};allfam={v['family'] for v in old}
    prev={v['family'] for v in q['cases']}
    names0=set().union(*(set(v['syn']) for v in pool if v['taxon'] in tax))
    use=[v for v in pool if v['new'] and v['taxon'] not in tax and not names0.intersection(v['syn'])]
    need(len({v['taxon'] for v in use})==len(use)>0,'taxonomy')
    tab=[dict(case=v['code'],taxon=v['taxon'],common=v['common'],family=v['family'],genus=v['genus'],
         in96=v['family'] in prev,priorFamily=v['family'] in allfam,flower=v['flower'],fruit=v['fruit'],
         nflower=len(v['flower_sources']),nfruit=len(v['fruit_sources']),different=bool(v['fruit'] and v['fruit']!=v['flower']),
         length=max(v['lengths'])) for v in use]
    log('families',1,3)
    stats=[]
    for label in ['all','outside96','outside76to96']:
        for test in ['flower','both','different','two_fields']:
            items=[v for v in tab if (label=='all' or not v['in96']) and
              (label!='outside76to96' or not v['priorFamily']) and (test=='flower' or v['fruit']) and
              (test in ('flower','both') or v['different']) and (test!='two_fields' or min(v['nflower'],v['nfruit'])>=2)]
            z=defaultdict(list);families=defaultdict(list)
            for v in items:
                z[v['family'],v['genus'],v['flower']].append(v)
                families[v['family'],v['flower']].append(v)
            groups=[k for k,v in z.items() if len(v)>=3]
            ng=len({k[:2] for k in groups});nf=len({k[0] for k in groups})
            stats.append(dict(scope=label,grade=test,n=len(items),families=len({v['family'] for v in items}),
                pairs=len({k[:2] for k,v in z.items() if len(v)>=2}),triples=ng,tripleFamilies=nf,
                looseFamilies=len({k[0] for k,v in families.items() if len(v)>=3}),
                ready=bool(ng>=20 and nf>=10 and test=='two_fields' and label=='outside76to96')))
    log('complete',3,3)
    return dict(size=len(pool),oldTaxa=len(tax),oldFamilies=len(allfam),panelFamilies=len(prev),bounds=stats),tab,stats
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
