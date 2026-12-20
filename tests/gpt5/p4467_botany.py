"""Secondary source adjudication only. Retain every original baseline score."""
import csv
from p4467_shared import (BASE,old,m,r,u,need,parent,Path,HERE,src,host,save,read,check_write,file_sha,
    validate_plan,digest,f64,HUES,subjects,execute,b,f,nat)
ROOT=BASE/'botany';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='77bde8d58b3c6e4291ecfff56fb9d33f5110366d3f0b37905670bde0a8a17bf0'
RULE=('After scoring audit all seven 16/16 main species plus two new Ilex neighbors and the old '
 'ILCO target. External reference cross-check, not independent model evidence. Use authoritative '
 'university, botanic garden, government or RHS plant profiles with species name. Record source href, '
 'reported flower color, ripe fruit color and potential bract/fruit/seed or cultivar ambiguity. '
 'Screen as consistent for a future narrower reference only when the true bloom and ripe fruit '
 'explicitly support the original singleton leaf labels without conflicting colors, ambiguous organs '
 'or cultivars. Fruit never validates general fruit or seed. Do not modify scores. '
 'Persist manually extracted facts and hash, no copied page text. Scope 10 selected cases. CPU 64MiB.')
def design():
    need(file_sha(nat.D/'index.json')==REF,'parent')
    with (nat.D/'pairs.csv').open(encoding='utf-8-sig') as stream:
        selected=[v for v in csv.DictReader(stream) if v['both']=='True' or v['symbol'] in ['ILCR2','ILVE']]
    with (r.D/'pairs.csv').open(encoding='utf-8-sig') as stream:
        selected.extend(v for v in csv.DictReader(stream) if v['symbol']=='ILCO')
    need(len(selected)==10,'set')
    meta=dict(source=REF,base=file_sha(r.D/'index.json'),audit=f.AUD)
    p=m.base_plan(__file__,[Path(nat.__file__),Path(b.__file__)],'P4467 七个稳定样本与三种冬青的开花和成熟果实资料交叉核查',
      '核对双部位同名、状态和允许颜色。','原有七个命中的花和成熟果实颜色均获外部资料单值支持。',
      '记录逐项来源，区分真正花和苞片，果实与种子分开。','生长状态、品种与植物学部位歧义。',RULE,'p4467-botany',10,
      selected,meta,dict(layers=[0],readouts=['noun'],targets=[],boundary='Source check only.'),meta)
    p['acquisition'].update(precision='Manual source cross-check, CPU only')
    validate_plan(p)
    return p,selected,meta
def prior():
    b.prior(nat)
    need(file_sha(r.D/'pairs.csv')==read(r.D/'index.json')['files']['pairs.csv'],'old')
def compute(q,s):
    save(D/'metadata.json',dict(checked=parent.now(),source=file_sha(ROOT/'facts.json')))
def score(q,s,first):
    source=ROOT/'facts.json'
    need(file_sha(source)==read(D/'metadata.json')['source'],'unchanged')
    evidence=read(source)
    table=[]
    for v in q:
        record=evidence[v['symbol']]
        need(record['species']==v['scientific'] and record['url'].startswith('https://'),'source')
        ok=record['bloom']==v['flower'] and record['ripe']==v['fruitseed'] and record['unambiguous']
        table.append(dict(case_id=v['symbol'],name=v['common'],original_flower=v['flower'],combined=v['fruitseed'],
            **record,consistent=ok,group='Ilex' if v['symbol'].startswith('IL') else 'seven'))
    return dict(stable_consistent=sum(x['consistent'] for x in table if x['group']=='seven'),n=7,
        validated_combined=0,scope='Source corroboration for future narrower wording only.'),table,[]
if __name__=='__main__':execute(src.arguments(),ROOT,design,compute,score,prior)
