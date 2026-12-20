"""Bound the aligned within-genus four-cell panel without reading predictions. Reuse archived plant facts."""
import csv,json,itertools,re,zipfile,collections
import networkx as nx
from tokenizers import Tokenizer
import p4471_early as e
from p4471_early import BASE,h,m,need,read,save,file_sha,src,execute,HERE,validate_plan,parent,digest
from p4467_shared import logger
ROOT=BASE/'panel';PF=ROOT/'preflight.json';D=ROOT/'local'
FILES=[BASE.parent/x for x in ['fruit_family_pair_search_v1/public-source-facts.zip',
    'fruit_index_strata_v1/new-source-facts.zip','fruit_index_completion_v1/new-source-facts.zip']]
FLOW=BASE.parent/'flower_species_colour_v1/species.csv'
M={'Black':'black','Blue':'blue','Brown/Copper':'brown','Gold/Yellow':'yellow','Green':'green','Orange':'orange',
   'Pink':'pink','Purple/Lavender':'purple','Red/Burgundy':'red','White':'white','Gray/Silver':'gray'}
RULE=('Existing 895 public NCSU/GBIF records. New question: within genus, both flower and fruit, aliases length matched. '
 'No model answers. Require accepted exact GBIF id, basic color sets disjoint across organs per species, '
 'no direct color cues per local exclusions; exact within-genus pairs with different ids. Tabulate all structurally '
 'eligible pairs before any maturity judgment. Independent GBIF vernacular agreement + unique name within acquired pool, '
 'match token length separately across Latin and common prompts. Require nonidentical disjoint between-entity color sets '
 'at one part or singleton same colors for protected comparisons. Count disjoint maximum matching, never one alias per species '
 'required to compute candidate upper limit. Need 20 disjoint pairs for evaluation, 2 independent evidence sources '
 'per fact, true flower not bract, mature external fruit surface not seed. No inference from absent fields or typicality '
 'from lists. Cross-link existing flower agreement only as leads. No model runs from this shortlist. CPU 600s.')
def design():
    assets={f.relative_to(BASE.parent).as_posix():file_sha(f) for f in [*FILES,FLOW]}
    q=dict(cases=[dict(ids=[],name=k,sha256=v) for k,v in assets.items()],identity=m.ident())
    s=dict(sources=assets,networkx=nx.__version__,mapping=M)
    p,_,_=e.make(__file__,'panel','P4471 同属两物种两部位的四格与同色控制材料核查',
        '检验更换物名和部位能否使用同一批材料。','既有资料足以支持 20 对同属双名等长组合。',
        '名称双源交集、分词、部位颜色集合与同属匹配，独立来源另核。',RULE,q,s,[],False)
    p['acquisition'].update(precision='CPU material only',inputs_sha256=digest(assets),
         capture=dict(layers=[0],readouts=['noun'],targets=[],boundary='Material only, no model'))
    p['dataset'].update(exposure='Archived NCSU and GBIF plant material only. Existing development population.')
    validate_plan(p)
    return p,q,s
def prior():m.ident()
def run(q,s):
    log=logger(D,600);log('start',0,3)
    data=[]
    for f in FILES:
        with zipfile.ZipFile(f) as z:
            for key in z.namelist():data.append(dict(json.loads(z.read(key)),record=key,archive=f.parent.name))
    need(len(data)==len(set(x['taxon'] for x in data))==895,'identity')
    pools=collections.defaultdict(set)
    for r in data:
        for a in r.get('aliases',[]):pools[m.canon(a)].add(r['taxon'])
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    def length(t):return len(tok.encode(t,add_special_tokens=False).ids)
    with FLOW.open(encoding='utf-8-sig') as f:
        flowers={}
        for x in csv.DictReader(f):
            vv=[x[k].lower().strip().replace('grey','gray') for k in ['GBIF_FC_frequent','TRY_FC_frequent','BIEN_FC_frequent','eFloras_FC']]
            obs=[z for z in vv if z not in ('na','','null','nan')]
            if len(obs)>=2 and len(set(obs))==1 and obs[0] in M.values():flowers[x['standard_taxon_name_binominal']]=obs[0]
    log('files',1,3)
    table=[]
    for r in data:
        n=r['taxon'];match=r.get('gbif_match') or {};name=n.split()
        it=dict(taxon=n,archive=r['archive'],record=r['record'],page=r.get('url'),genus=name[0],id=match.get('usageKey'),
             names=[],latin=length(n),flora=flowers.get(n),reason=None)
        table.append(it)
        if r['state']!='accepted' or match.get('status')!='ACCEPTED' or match.get('matchType')!='EXACT' or match.get('canonicalName')!=n or not it['id']:
            it['reason']='identity';continue
        if m.cue('',n):it['reason']='name cue';continue
        raw=[r['fields'].get(k+' Color',[]) for k in ('Flower','Fruit')]
        if not all(raw) or not all(c in M for v in raw for c in v):
            it['reason']='missing or unsupported';continue
        x,y=[sorted(set(M[k] for k in v)) for v in raw]
        it.update(flower=x,fruit=y)
        if set(x)&set(y):it['reason']='overlap';continue
        names={m.canon(k['name']) for k in r['english']}
        for a in sorted(r['aliases']):
            c=m.canon(a)
            if (re.fullmatch("[a-zA-Z][a-zA-Z' -]{1,58}",a) and not m.cue(a,n) and c in names and
                len(pools[c])==1 and not set(c.split())&set(n.lower().split()) and 'cultivar' not in c):
                it['names'].append([a,length(a)])
    save(D/'roster.json',table);log('subjects',2,3)
    edges=[]
    for a,b in itertools.combinations([v for v in table if not v['reason']],2):
        if a['genus']!=b['genus'] or a['id']==b['id']:continue
        opts=[[s,t] for s,i in a['names'] for t,j in b['names'] if i==j]
        different=[k for k in ('flower','fruit') if not set(a[k])&set(b[k])]
        same=[k for k in ('flower','fruit') if a[k]==b[k] and len(a[k])==1]
        edges.append(dict(A=a['taxon'],B=b['taxon'],genus=a['genus'],latin=a['latin']==b['latin'],aliases=opts,
            differing=different,same=same,consistent=all(x['flora'] in x['flower'] for x in (a,b)),
            singleton=all(len(x[k])==1 for x in (a,b) for k in ('flower','fruit'))))
    save(D/'edges.json',edges);log('matching',3,3)
def score(q,s,first):
    roster=read(D/'roster.json');edges=read(D/'edges.json')
    out=dict(total=len(roster),passed=sum(not r['reason'] for r in roster),
        aliases=sum(bool(r['names']) for r in roster),signals={},eligible_for_model=False)
    for mode in ['any','latin','alias','both','both_flora','both_single','both_single_flora']:
        for kind in ['any','differing','same','mixed']:
            sel=[v for v in edges if (mode=='any' or ((mode=='alias' or v['latin']) and (mode=='latin' or v['aliases'])))
                and ('flora' not in mode or v['consistent']) and ('single' not in mode or v['singleton'])
                and (kind=='any' or (kind=='mixed' and v['same'] and v['differing']) or (kind!='mixed' and v[kind]))]
            G=nx.Graph();G.add_edges_from((v['A'],v['B']) for v in sel)
            out['signals'][mode+'_'+kind]=dict(edges=len(sel),genera=len({v['genus'] for v in sel}),
              disjoint=len(nx.max_weight_matching(G,maxcardinality=True)))
    return out,roster,edges
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
