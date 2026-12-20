"""P4476. Species and organ feasibility under identity, provenance and prior-question exclusions."""
import csv,re,itertools
from collections import defaultdict,Counter
import networkx as nx
import p4475_panel as p
import p4471_panel as nc
import p4476_source as nh
from p4475_panel import (mat,need,read,save,check_write,file_sha,digest,HUES,BASE as OLD,
    src,execute,logger,parent,Tokenizer,validate_plan,HERE,lines,b,np,threadpool_limits,floats)
BASE=nh.BASE;ROOT=BASE/'inventory';PF=ROOT/'preflight.json';D=ROOT/'local'
REF='67fc59a79033bb098ac90e81ccd16030e8163894024c581aad815a1f3dde477f'
RULE=('New pinned CC BY Natural History Museum NLP table joined on exact botanical binomial. No seed, petal, '
 'corolla or bract proxy. Compare Katori-Oguro four flower columns, NHM direct flower/fruit and existing '
 'P4471 pre-model NCSU roster where present. Require all present basic labels agree, reject unsupported and '
 'multicolor, no splitting. Separate two or more named Katori columns, multi-table agreements and single '
 'field development. NHM NLP not independent evidence or proof of fruit maturity. Require accepted USDA '
 'entry, unique common in catalogue, disjoint aliases and no cues. Search both names and recorded synonyms '
 'in P4475 prior plus P4475 and old panels. Only unused names for new subjects; audit potential P4475 '
 'unasked vernacular aliases separately. Report max one dyad per genus and both-length-aligned subsets. '
 'Full material threshold >=20 different and >=8 same flower genera, >=12 different flower-fruit genera '
 'with corroboration. Development only if >=40 different flower genera at any grade. No old outputs or model. '
 'CPU disk 1GiB 900s.')
def make(entry,tag,title,hyp,method,rule,q,s,extra=(),gpu=False,layers=(0,),boundary='Material only',generation=0):
    code=['p4471_panel.py','p4475_panel.py','p4475_natural.py','p4475_forecast.py','p4475_cuda.py',
          'p4475_causal.py','p4476_source.py','p4476_inventory.py']+list(extra)
    plan,_,_=p.make(entry,tag,title,hyp,method,rule,q,s,code,gpu,layers,boundary,generation)
    plan['dataset'].update(id='p4476-'+tag,exposure='Development. Scope of historical questions frozen. No independent botanical ground truth. Prior aliases reported separately.')
    plan['analysis']['method_version']='p4476-'+tag+'-v1'
    plan['family_ids']+=['plant-nhm-traits-4476']
    validate_plan(plan)
    return plan,q,s
def design():
    history=read(p.D/'selection.json')['history'].copy()
    for f in [p.D/'pool.json',OLD/'natural/local/questions.json',OLD/'causal/local/questions.json',OLD/'dose/local/questions.json',
              mat.ROOT/'local/questions.json',mat.ROOT/'natural/local/questions.json']:
        if f.is_file():history[f.relative_to(BASE.parent).as_posix()]=file_sha(f)
    assets={u.relative_to(BASE.parent).as_posix():file_sha(u) for u in [p.F,nh.F,nh.D/'source.json',mat.USDA,nc.D/'roster.json']}
    q=dict(**mat.ident(),cases=[dict(ids=[],assets=assets,history=digest(history))])
    return make(__file__,'inventory','P4476 扩充植物花果来源与未问双名称的同属匹配上限',
        '补充直接花果记录后，两个名称的独立物种可以满足同属及花果配对。',
        '严格核对属种、异名、词形和原始标签，分列来源、既有暴露及分词等长条件。',RULE,q,
        dict(history=history,assets=assets,previous=REF,seed=4476,nx=nx.__version__))
def prior():
    need(file_sha(OLD/'verification.json')==REF,'P4475 check')
    nh.check(nh.F.read_bytes())
    need(file_sha(nh.F)==read(nh.D/'source.json')['sha256'],'NLP source')
    need(file_sha(p.F)=='c160efd080ac560fc933f3b372e90584731be42b3b6d0c975ce9857615f6ebf2','species')
    need(file_sha(nc.D/'roster.json')==read(nc.D/'index.json')['files']['roster.json'],'roster')
    for u,v in read(p.D/'selection.json')['history'].items():need(file_sha(BASE.parent/u)==v,'prior question drift')
def clean(x):
    a=x.strip().lower().replace('grey','gray')
    return '' if a in ('na','nan','null') else a
def inspect_data(log):
    names,db,syn=mat.catalogue()
    accepted=defaultdict(list)
    commons={}
    with mat.USDA.open(encoding='cp1252',errors='replace',newline='') as f:
        for j,v in enumerate(csv.DictReader(f),2):
            if not v['Synonym Symbol'] and v['Symbol'] in db:commons[v['Symbol']]=(j,v['Common Name'])
    for t,(taxon,alias,family) in db.items():accepted[taxon].append(t)
    counts=Counter();pool={};ix=defaultdict(set)
    for taxon,ids in accepted.items():
        if len(ids)!=1:continue
        t=ids[0];n,key,fam=db[t];line,c=commons[t]
        if not key or len(names[key])!=1 or not fam:continue
        if not re.fullmatch("[A-Za-z][A-Za-z' -]{1,58}",c) or mat.cue(c,n) or set(key.split())&set(n.lower().split()):continue
        if set(n.lower().split()+key.split())&set(HUES) or re.search('candida|cardinalis|indigo|a[u]?rantia|punice|sanguine|caesi|citrin|croce|carmine|ochroleuc|cerule|azure|maculat',n.lower()):continue
        aliases=sorted(({key,mat.canon(taxon)}|syn[t])-{''})
        for a in aliases:ix[a].add(taxon)
        pool[taxon]=dict(taxon=taxon,genus=taxon.split()[0],family=fam,common=c,code=t,usda=line,
             syn=aliases,flower_sources={},fruit_sources={},raw={})
    log('names',1,7)
    cols=['GBIF_FC_frequent','TRY_FC_frequent','BIEN_FC_frequent','eFloras_FC']
    for f,field,kind in [(nh.F,'taxon','NHM'),(p.F,'standard_taxon_name_binominal','KO')]:
        with f.open(encoding='utf-8-sig',newline='') as inp:
            for line,x in enumerate(csv.DictReader(inp),2):
                name=x[field].strip()
                if kind=='NHM':
                    counts['NHM_rows']+=1
                    for k in ('flower','fruit'):
                        a=clean(x[k+' colour'])
                        if a:counts['NHM_'+k]+=1
                        if a in HUES:counts['NHM_simple_'+k]+=1
                if name not in pool:continue
                r=pool[name]
                if kind in r['raw']:r['duplicate']=True
                if kind=='NHM':
                    r['raw'][kind]=[line,x['wfo'],x['flower colour'],x['fruit colour']]
                    for k in ('flower','fruit'):
                        a=clean(x[k+' colour'])
                        if a:r[k+'_sources'][kind]=a
                else:
                    r['raw'][kind]=[line]+[x[k] for k in cols]
                    for k in cols:
                        a=clean(x[k])
                        if a:r['flower_sources'][k]=a
    for v in read(nc.D/'roster.json'):
        if v['taxon'] in pool and 'flower' in v and 'fruit' in v:
            r=pool[v['taxon']];r['raw']['NCSU']=[v['archive'],v['record'],v['page']]
            for k in ('flower','fruit'):r[k+'_sources']['NCSU']='|'.join(v[k])
    log('sources',2,7)
    out=[]
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    for r in pool.values():
        if r.get('duplicate') or any(len(ix[a])!=1 for a in r['syn']):continue
        for k in ['flower','fruit']:
            z=r[k+'_sources'];labels=set(z.values())
            r[k]=next(iter(labels)) if len(labels)==1 and labels<=set(HUES) else ''
            if z:counts[k+'_linked']+=1
            if not r[k] and z:counts[k+'_conflict_or_complex']+=1
        if not r['flower']:continue
        r['support']=len(r['flower_sources'])
        r['grade']='multiple' if r['support']>=2 else 'single'
        r['old_rule']=len(set(r['flower_sources'])&set(cols))>=2
        encoded=[tok.encode(r[x],add_special_tokens=False).ids for x in ('taxon','common')]
        r['lengths']=list(map(len,encoded));r['shared']=len(set(encoded[0])&set(encoded[1]))
        if max(r['lengths'])<=15:out.append(r)
    return out,counts
def groupings(data):
    pools=defaultdict(list)
    for v in data:pools[v['genus']].append(v)
    return pools
def run(q,s):
    log=logger(D,900);log('start',0,7)
    pool,counts=inspect_data(log)
    histories=s['history']
    found,n=mat.history(dict(prior=histories),set().union(*(set(v['syn']) for v in pool)),lambda i,n:log('history',i,n))
    counts['files']=n
    last={v['noun']:v for v in read(p.D/'pool.json')['cases']}
    for v in pool:
        v['seen']={a:found[a] for a in v['syn'] if a in found}
        v['new']=not v['seen'] and v['taxon'] not in last
        v['alias_only']=v['taxon'] in last and mat.canon(v['common']) not in found
    save(D/'pool.json',pool);save(D/'counts.json',dict(counts))
    log('done',7,7)
def score(q,s,first):
    rows=read(D/'pool.json')
    rep=read(D/'counts.json');stats=[]
    for part in ['new','alias_only','all']:
        data=[r for r in rows if part=='all' or r[part]]
        for grade in ['old_rule','multiple','any']:
            sub=[v for v in data if grade=='any' or (v['old_rule'] if grade=='old_rule' else v['support']>=2)]
            org=[v for v in sub if v['fruit'] and v['fruit']!=v['flower']]
            t=dict(part=part,grade=grade,species=len(sub),genera=len(groupings(sub)),families=len(set(v['family'] for v in sub)),
                organ=len(org),organ_genera=len(groupings(org)),organ_multi=len(groupings([v for v in org if len(v['fruit_sources'])>=2])),
                no_common_tokens=sum(v['shared']==0 for v in sub))
            for kind in ['diff','same']:
                for match in ['free','latin','both','no_tokens']:
                    count=0
                    for group in groupings(sub).values():
                        if any((v['flower']==w['flower'])==(kind=='same') and
                                (match!='latin' or v['lengths'][0]==w['lengths'][0]) and
                                (match!='both' or v['lengths']==w['lengths']) and
                                (match!='no_tokens' or v['shared']==w['shared']==0)
                                for v,w in itertools.combinations(group,2)):count+=1
                    t[kind+'_'+match]=count
            rep[part+'_'+grade]=t;stats.append(t)
    u=rep['new_multiple']
    rep['full']=u['diff_both']>=20 and u['same_both']>=8 and u['organ_multi']>=12
    rep['development']=rep['new_any']['diff_free']>=40
    return rep,[dict(taxon=v['taxon'],common=v['common'],flower=v['flower'],fruit=v['fruit'],support=v['support'],
                 new=v['new'],alias_only=v['alias_only'],genus=v['genus']) for v in rows],stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
