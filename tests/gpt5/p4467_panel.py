"""Prospective list for P4467. No previous rank receives the new species activations."""
import csv,re,time
import p4466_run as b,p4466_neighbors as near,p4466_project as pr
from p4466_run import (np,BASE as old,m,r,u,need,parent,Path,HERE,src,host,save,read,check_write,file_sha,
    validate_plan,digest,f64,HUES,subjects,execute)
BASE=old.parent/'p4467'
ROOT=BASE/'panel'
PF=ROOT/'preflight.json'
D=ROOT/'local'
AUD='9916724abcd562368b0b428f7ae1133eba85c632aae267f110e40762b8bd88d0'
NREF='cb6c08e9bee8da6127eee2b4f3db6a6504a7e14a3063f41448e74c4156de0a6f'
RULE=('Use 65 P4464 reserve species only. New model inputs, known metadata, nonrandom leftovers. '
 'Audit symbol, both names, full binomial and family versus the original USDA source pair and current '
 'prior question history (only delta from P4464). Flag overlapping synonyms, spelling, species, genus, '
 'family and noun tokens. Never treat composite Fruit/Seed as specific fruit. Exclude prior exact aliases '
 'or duplicates if present. Freeze top-7 predictions of worst local B34 other-species damage before '
 'seeing new states, 46 P4466 addresses in both methods, using a) common lexical token Jaccard '
 'or both fitted names as appropriate; b) same genus first then same ordering; c) same family '
 'then lexical. Ties by symbol. No labels for ranking. Exclude no direction. Primary prediction uses '
 'aliases and genus-first, comparison lexical-only and family-first. 8 pilot species by hash for '
 'format gate, main remainder. Keep all, forecast both combined and main only. >=32 distinct, >=8 families '
 'before model study. CPU metadata, 300s, 1GiB. No inference.')
def origin():
    need(file_sha(old/'verification.json')==AUD and file_sha(near.D/'index.json')==NREF,'origin')
    need(file_sha(m.D/'index.json')==r.REF,'materials')
    return b.data()
def prior():
    r.verify_inputs();b.prior(near);b.prior(pr)
    need(src.inventory(m.D)==read(m.D/'index.json')['files'],'old materials')
def delta():
    before=read(m.D/'sources.json')['prior']
    return {x:h for x,h in m.inputs().items() if not x.startswith(('p4467/','p4464/')) and before.get(x)!=h}
def design():
    q,s=origin()
    meta=dict(old=r.REF,source=m.URL,usda=file_sha(m.USDA),added=delta(),audit=AUD,previous=NREF,
              rows=digest(s),files=src.inventory(m.SOURCE))
    p=m.base_plan(__file__,[HERE/'p4466_run.py',HERE/'p4466_neighbors.py',HERE/'p4466_project.py',Path(r.__file__)],
        'P4467 USDA 剩余物种核查与新对象误伤名单的先验冻结','检验同属和名字相似能否定位局部改动最大的未参与拟合物种。',
        '已有来源可提供至少 32 个未用物种。','重查名录、旧材料及词元，事先固定排名。',
        '同属集中、剩余样本非随机、不同来源沿用同一登记、明示或隐含颜色名。',RULE,
        'p4467-panel',65,meta,s,dict(layers=[0],readouts=['noun'],targets=[],boundary='Metadata and IDs only.'),meta)
    p['acquisition'].update(precision='CPU metadata, existing tokenizer')
    validate_plan(p)
    return p,q,s
def compute(q,s):
    save(D/'delta.json',delta())
def words(tok,t):return set(tok.encode(t,add_special_tokens=False).ids)
def score(q,s,first):
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    labels,by_code,syn=m.catalogue()
    def load(path):
        with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
    rows=[x for x in load(m.D/'cases.csv') if x['reason']=='reserve']
    need(len(rows)==65,'pool')
    actual={x['symbol']:x for x in load(m.SOURCE/'plants.csv')}
    old_names={m.canon(x['noun']) for x in q['cases']}
    terms={x['case_id']:{m.canon(x['common']),m.canon(x['scientific'])}|syn[x['case_id']] for x in rows}
    past=read(D/'delta.json')
    need(past==delta(),'delta')
    hits,nscan=m.history(dict(prior=past),set.union(*terms.values()),lambda *x:None)
    approved=[];info=[]
    for x in sorted(rows,key=lambda r:digest([4467,'pilot',r['case_id']])):
        i=x['case_id'];t=actual[i]
        common=x['common'];lat=x['scientific'];fam=x['family']
        need((lat,m.canon(common),fam)==by_code[i] and labels[m.canon(common)]=={lat} and
          m.binomial(t['scientific_name'])==lat and t['common_name'].strip()==common and t['family']==fam,'taxon')
        need(all(x[a]==t[v].strip().lower().replace('grey','gray') in HUES for a,v in
             [('flower','Flower Color'),('fruitseed','Fruit/Seed Color')]) and not m.cue(common,lat),'facts')
        overlap=sorted(terms[i]&(old_names|set(hits)))
        new=not overlap and not any(y['scientific']==lat for y in approved)
        row=dict(x,admit=new,overlap='|'.join(overlap),stage=('pilot' if len(approved)<8 else 'main') if new else 'exclude',
            oldgen=any(v['genus']==x['genus'] for v in q['cases']),oldfam=any(v['family']==fam for v in q['cases']),
            zero=not bool(words(tok,common)&words(tok,lat)))
        if new:approved.append(row)
        info.append(row)
    pred=[]
    for mode in ['common','aliases']:
        for ep in s['endpoints']:
            x=q['cases'][ep]
            names=[words(tok,x['noun'])]
            if mode=='aliases':names.append(words(tok,q['cases'][ep+8]['noun']))
            ranks=[]
            for idx,it in enumerate(approved):
                jac=max(near.sim(words(tok,it[key]),names) for key in ['common','scientific'])
                ranks.append(dict(case_id=f"{mode}_{ep}_{it['case_id']}",mode=mode,ep=ep,symbol=it['case_id'],
                    stage=it['stage'],dest=idx,genus=it['genus']==x['genus'],family=it['family']==x['family'],lex=jac))
            for kind in ['lex','genus','family']:
                order=sorted(ranks,key=lambda v:(0 if kind=='lex' else -int(v[kind]),-v['lex'],v['symbol']))
                for label,pool in [('all',order),('main',[z for z in order if z['stage']=='main'])]:
                    for h in order:h[kind+'_'+label]=pool.index(h)+1 if h in pool else 0
            pred+=ranks
    if first:
        save(D/'panel.json',approved)
        save(D/'forecast.json',pred)
    need(read(D/'panel.json')==approved and read(D/'forecast.json')==pred,'forecasts')
    fam=len({x['family'] for x in approved})
    return dict(reserve=len(rows),ok=len(approved),families=fam,old_names=len(rows)-len(approved),
        origin_scan=nscan,genera=len({x['genus'] for x in approved}),distinct_tokens=sum(x['zero'] for x in approved),
        oldgen=sum(x['oldgen'] for x in approved),oldfam=sum(x['oldfam'] for x in approved),
        directions_with_genus=len({v['ep'] for v in pred if v['genus']}),different=sum(x['flower']!=x['fruitseed'] for x in approved),
        passed=len(approved)>=32 and fam>=8),info,pred
if __name__=='__main__':
    check_write(BASE,2**30)
    BASE.mkdir(exist_ok=True)
    execute(src.arguments(),ROOT,design,compute,score,prior)
