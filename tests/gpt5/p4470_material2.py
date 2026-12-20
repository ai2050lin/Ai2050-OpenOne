"""Harvest independent inputs, preserve source conflicts and exposure. No new model answers read."""
from collections import Counter
import csv,re,json,networkx as nx,itertools
from tokenizers import Tokenizer
from p4470_heads import BASE,g,m,need,read,file_sha,save,Path,HERE,parent,src,execute,HUES,validate_plan,b,check_write
from p4467_shared import logger
ROOT=BASE/'material2';PF=ROOT/'preflight.json';D=ROOT/'local'
F=BASE.parent/'flower_species_colour_v1/species.csv'
O=BASE.parent/'plant_alias_organ_v1/panel.jsonl'
RULE=('Retry history passing source after premeasurement KeyError prior. Local Katori/Oguro 2025 doi:10.5281/zenodo.19130722. Require >=2 agreeing named databases, '
 'all present exact basic, USDA accepted species, unique English common name. Remove explicit name color '
 'hints, either synonym in previous declared P4464-style question scope or P4464 panel. No guarantee '
 'independent botanical sources. Pair same genus where possible, prefer equal-length both common and '
 'scientific names, then either one. Require primary families absent from the 192 P4464+4467 species, '
 'separate familiar families (same genus prioritized). At most 96 disjoint pairs per stratum selected by '
 'deterministic ordering, no model answers. Different flower only; main go if >=32 new-family pairs; '
 'secondary pilot if >=8. Separately reuse 44 NCSU records with nonoverlapping flower and fruit '
 'reference sets, prior exposure, report material conflicts without reinterpreting ripe fruit. CPU 900s.')
def design():
    need(file_sha(F)=='c160efd080ac560fc933f3b372e90584731be42b3b6d0c975ce9857615f6ebf2' and
       file_sha(O)=='78a411b464521baec5ae4c8eaa5b068462fa2e2582e104cbd6e1a67d8afabbcf','assets')
    hist={k:v for k,v in m.inputs().items() if not k.startswith('p4470/')}
    for x in (g.r.D/'questions.json',F.parent/'congeneric-alias-card/panel.json'):
        hist[x.relative_to(BASE.parent).as_posix()]=file_sha(x)
    data=dict(plants=file_sha(F),ncsu=file_sha(O),catalogue=file_sha(m.USDA),prior=hist,nx=nx.__version__,model=m.ident())
    s=dict(previous=hist)
    p=m.base_plan(__file__,[HERE/'p4466_run.py',HERE/'p4470_heads.py'],'P4470 核对未进旧问题的两库一致花色与双名称双部位材料',
         '跨名称、科和部位检验前文读取。','旧资料可提供 32 个未测科的等长对。','按学名、俗名、属科和切词去重。',
         '名称歧义和数据库共用观察。',RULE,'p4470-material2',1,data,s,dict(layers=[0],readouts=['noun'],targets=[],boundary='Offline dataset only.'),dict(scope='species file'))
    p['acquisition'].update(precision='CPU text + existing tokenizer')
    validate_plan(p)
    return p,data,s
def prior():m.ident()
def run(q,s):
    log=logger(D,900);log('start',0,1)
    names,cat,other=m.catalogue()
    ndb={v[0]:(k,v[2]) for k,v in cat.items() if names[v[1]]=={v[0]}}
    common={}
    with m.USDA.open(encoding='cp1252',errors='replace',newline='') as f:
        for x in csv.DictReader(f):
            if not x['Synonym Symbol']:common[x['Symbol']]=x['Common Name']
    prior_rows=g.p.data()['cases']
    fam={x['family'] for x in prior_rows}
    taxa={x['noun'] for x in prior_rows}
    cols=['GBIF_FC_frequent','TRY_FC_frequent','BIEN_FC_frequent','eFloras_FC']
    candidates=[];terms=set();counts=Counter()
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    with F.open(encoding='utf-8-sig',newline='') as f:
        for line,x in enumerate(csv.DictReader(f),2):
            n=x['standard_taxon_name_binominal'].strip()
            if n not in ndb:continue
            values=[x[k].strip().lower().replace('grey','gray') for k in cols]
            actual=[v for v in values if v not in ('','na','nan','null')]
            counts['USDA']+=1
            if len(actual)<2 or len(set(actual))!=1 or actual[0] not in HUES:continue
            counts['agree']+=1
            code,family=ndb[n];c=common[code]
            if not re.fullmatch("[a-zA-Z][a-zA-Z' -]{1,58}",c) or m.cue(c,n) or n in taxa or c in taxa or not family:continue
            syn=sorted({m.canon(n),m.canon(c)}|other[code])
            terms.update(syn)
            obj=dict(symbol=code,genus=n.split()[0],family=family,common=c,scientific=n,values=values,flower=actual[0],
                line=line,novel=family not in fam,syn=syn,lens=[len(tok.encode(v,add_special_tokens=False).ids) for v in [c,n]])
            candidates.append(obj)
    need(len(candidates)==len({o['symbol'] for o in candidates}),'unique')
    found,nfiles=m.history(q,terms,lambda i,n:log('history',i,n))
    used=set();pool=[]
    for o in sorted(candidates,key=lambda x:m.digest([4470,x['symbol']])):
        why=next((found[k] for k in o['syn'] if k in found),'')
        if not why and used.intersection(o['syn']):why='synonym overlap'
        o['excluded']=why
        if not why:
            used.update(o['syn']);pool.append(o)
    save(D/'sources.json',dict(candidates=candidates,counts=dict(counts),columns=cols,checked=nfiles))
    pairs=[]
    for novel in [True,False]:
        cells=[x for x in pool if x['novel']==novel]
        # Deterministic priority greedy, explicitly not a maximum count.
        edges=[]
        for i,j in itertools.combinations(range(len(cells)),2):
            v,w=cells[i],cells[j]
            if v['flower']==w['flower']:continue
            kinds=[k for p,k in enumerate(['common','scientific']) if v['lens'][p]==w['lens'][p]]
            if not kinds:continue
            edges.append((v['genus']!=w['genus'],-len(kinds),i,j,kinds))
        locked=set()
        for _,_,i,j,kinds in sorted(edges):
            if locked&{i,j}:continue
            locked.update([i,j]);pairs.append(dict(novel=novel,one=cells[i],two=cells[j],names=kinds))
            if len(locked)>=192:break
    save(D/'pairs.json',pairs)
    extra=[json.loads(x) for x in O.read_text(encoding='utf-8').splitlines()]
    save(D/'organ.json',[x for x in extra if x['eligible'] and not set(x['colors']['flower'])&set(x['colors']['fruit'])
          and all(k in HUES for u in ['flower','fruit'] for k in x['colors'][u]) and not m.cue(x['alias'],x['taxon'])])
    log('done',1,1)
def score(q,s,first):
    srcs=read(D/'sources.json');pairs=read(D/'pairs.json');organ=read(D/'organ.json')
    stats={}
    for novel,name in [(True,'new'),(False,'known')]:
        sel=[z for z in pairs if z['novel']==novel]
        stats[name]=dict(pairs=len(sel),both=sum(len(x['names'])==2 for x in sel),
            genus=sum(x['one']['genus']==x['two']['genus'] for x in sel),
            families=len({x[k]['family'] for x in sel for k in ['one','two']}))
    info=[dict(case_id=x['symbol'],family=x['family'],name=x['scientific'],alias=x['common'],novel=x['novel'],
               color=x['flower'],line=x['line'],excluded=x['excluded']) for x in srcs['candidates']]
    summary=[dict(first=x['one']['symbol'],second=x['two']['symbol'],novel=x['novel'],names=x['names']) for x in pairs]
    return dict(**stats,ncsu=len(organ),source=srcs['counts'],pass_new=stats['new']['pairs']>=32),info,summary
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior)
