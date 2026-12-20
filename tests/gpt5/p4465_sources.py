"""P4465. Audit existing open sources for unambiguous flower AND fruit facts with two names."""
from collections import defaultdict,Counter
import csv,json,re,traceback
from p4465_predict import (r,m,a,src,host,BASE,parent,Path,check_write,read,save,digest,need,HUES,file_sha,validate_plan)
ROOT=BASE/'sources'
D=ROOT/'local'
PF=ROOT/'preflight.json'
PLAN=ROOT/'plan.json'
NC=a.BASE/'plant_alias_organ_v1'
AUS=a.BASE/'plant_part_color_material_v1'/'paired-material.jsonl'
US=m.SOURCE/'plants.csv'
RULE=('Local metadata audit. Compare all 183 NC State records and exact GBIF pairings with '
 'P4464 USDA and earlier Australian paired-material metadata at accepted literal binomial. '
 'Never equate Fruit/Seed with Fruit; only report USDA overlap. Require single basic colour per field, '
 'different across fields. A combined slash category on NC State remains ambiguous in strict panel. '
 'Second diagnostic panel permits the historical palette mapping, never substitutes for strict. '
 'Alias must be corroborated by GBIF, unique in pool, no Latin name tokens or basic hue cues. '
 'Track old 44 and P4464 128 exposures and external ambiguity. Dual-colour source support requires '
 'the same singleton colours in the Australian records too. Minimum 20 before proposing a two-part '
 'natural study. Known development material only, no source refresh, no model. CPU 180s, 64MiB.')
CROSS={'Black':'black','Blue':'blue','Brown/Copper':'brown','Gold/Yellow':'yellow','Green':'green','Orange':'orange','Pink':'pink',
         'Purple/Lavender':'purple','Red/Burgundy':'red','White':'white','Gray/Silver':'gray'}
def design():
    meta={'files':src.inventory(NC/'source'),'panel':file_sha(NC/'panel.jsonl'),'aus':file_sha(AUS),
          'US':file_sha(US),'recent':file_sha(m.D/'panel.json')}
    need(len(meta['files'])==183,'scope')
    plan=m.base_plan(__file__,[],'P4465 双部位材料再利用，核对大学花果、GBIF 别名、澳洲器官与 USDA 字段',
        '排查现成本地资料能否补充双名称且有独立对照的两条颜色事实。','既有来源能交叉核验至少 20 个不同物种。',
        '仅复用已公开的事实元数据，区分名称证据与颜色证据。','同名异物、多色、多状态和果实种子混合。',RULE,
        'p4465-sources',183,meta,meta['files'],dict(layers=[0],readouts=['noun'],targets=[],boundary='Metadata only.'),
        dict(old='plant_alias_organ_v1',paired='plant_part_color_material_v1'))
    plan['acquisition'].update(precision='CPU text only',model_id='NC State Extension, GBIF, USDA and Australian organ summaries')
    validate_plan(plan)
    return plan,meta
def norm(s):return ' '.join(re.findall('[a-z]+',s.lower()))
def scan():
    rows=[read(v) for v in sorted((NC/'source').glob('*.json'))]
    old={json.loads(v)['taxon'] for v in (NC/'panel.jsonl').read_text(encoding='utf-8-sig').splitlines()}
    recent={x['scientific'] for x in read(m.D/'panel.json')}
    aus={x['taxon']:x for x in map(json.loads,AUS.read_text(encoding='utf-8-sig').splitlines())}
    with US.open(encoding='utf-8-sig',newline='') as f:us={m.binomial(x['scientific_name']) for x in csv.DictReader(f)}
    names=defaultdict(set)
    for x in rows:
        if x.get('page_name'):
            for s in x.get('aliases',[]):names[norm(s)].add(x['page_name'])
    out=[]
    for v in rows:
        tax=v['taxon']
        gb=v.get('gbif_match',{}) or {}
        eligible=(v.get('state')=='accepted' and v.get('page_name')==tax==gb.get('canonicalName') and
             gb.get('matchType')=='EXACT' and gb.get('rank')=='SPECIES' and gb.get('status')=='ACCEPTED' and
             bool(gb.get('family')) and v.get('gbif_truncated')==False)
        pool=Counter(norm(z['name']) for z in v.get('english',[]))
        aliases=[]
        if eligible and not re.search('^(alb[auio]|rub[er]|rubr|nigr|noir|flav|lute|coccin|virid|purpur|violac|caerul|aure|argente|glauc|azure)',tax.split()[1]):
            for z in v.get('aliases',[]):
                clean=norm(z)
                if (re.fullmatch(r"[A-Za-z][A-Za-z '\-]{1,55}",z) and pool[clean] and len(names[clean])==1 and
                    not set(clean.split())&set(tax.lower().split()) and not re.search(
                    'black|blue|brown|gr[ae]y|green|orange|pink|purple|red|white|yellow|silver|gold|scarlet|crimson|violet|lavender|indigo|ivory|burgundy|bronze|copper|cream|ebony|cultivar',clean)):
                    aliases.append(z)
        alias=min(aliases,key=lambda z:(-pool[norm(z)],len(z),z)) if aliases else ''
        fields=v.get('fields',{}) or {}
        hues=[list(filter(None,fields.get(k,[]))) for k in ['Flower Color','Fruit Color']]
        single=all(len(z)==1 and z[0] in CROSS for z in hues)
        labels=[CROSS[z[0]] for z in hues] if single else ['','']
        raw=single and not any('/' in x[0] for x in hues)
        loose=bool(alias and single and labels[0]!=labels[1])
        strict=loose and raw
        ext=aus.get(tax,{})
        ext_hues=ext.get('colors',{})
        matched=bool(strict and ext.get('precise') and all(ext_hues.get(k)==[y] for k,y in zip(['flower','fruit'],labels)))
        out.append(dict(case_id=tax,valid_identity=eligible,alias=alias,family=gb.get('family'),ncsu=v.get('resolved_page'),
          gbif=v.get('vernacular_url'),flower='|'.join(hues[0]),fruit='|'.join(hues[1]),single=single,loose=loose,
          strict=strict,prior=tax in old,recent=tax in recent,usda_overlap=tax in us,australia_overlap=tax in aus,
          australian_labels=json.dumps(ext_hues,sort_keys=True),double=matched,added=strict and tax not in old|recent))
    need(len(out)==len(set(x['case_id'] for x in out))==183,'exact list')
    summary={k:sum(bool(v[k]) for v in out) for k in ['valid_identity','alias','single','loose','strict','added','usda_overlap','australia_overlap','double']}
    summary.update(admitted=summary['double']>=20,old44=len(old),aus=len(aus))
    return summary,out,[]
def main(args):
    check_write(ROOT,2**26)
    p,meta=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    if args.action=='local':
        D.mkdir()
        record=dict(start=parent.now(),run_id=None,state='failed')
        try:
            save(D/'metadata.json',meta)
            host.write(D,*scan(),first=True)
            need(p==design()[0],'drift')
            record['state']='completed'
        except BaseException:
            record.update(error=traceback.format_exc())
            raise
        finally:
            record.update(end=parent.now(),files=src.inventory(D))
            save(D/'index.json',record)
    need(read(D/'index.json')['files']==src.inventory(D),'index')
    host.write(D,*scan(),first=False)
    print(read(D/'conclusion.json'),file_sha(D/'index.json'))
if __name__=='__main__':main(src.arguments())
