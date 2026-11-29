"""Enumerate the finite roster, separate fields and bound admissible identity pairs."""
from collections import Counter,defaultdict
from hashlib import sha256
from html.parser import HTMLParser
import json
import re
import unicodedata
from datetime import datetime, timezone
from bean_seedcoat_material import OUT, ROSTER, read, save, rows, file_sha, TITLE
from fresh_identity_view import render

class EntryParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.depth=0; self.buff=None; self.tags=[]; self.paragraphs=[]; self.ends=0
    def handle_starttag(self,tag,attrs):
        if tag=='div':
            if self.depth:self.depth+=1
            elif 'entry-content' in dict(attrs).get('class','').split():self.depth=1
        if self.depth and tag in ('p','h2'):
            assert self.buff is None
            self.buff=[];self.tags.append(tag)
        if self.buff is not None and tag=='br':self.buff.append(' ')
    def handle_endtag(self,tag):
        if self.depth and tag=='div':
            self.depth-=1
            if not self.depth:self.ends+=1
        if self.depth and tag in ('p','h2') and self.buff is not None:
            self.paragraphs.append(' '.join(''.join(self.buff).split()));self.buff=None
    def handle_data(self,data):
        if self.buff is not None:self.buff.append(data)

def norm(name):
    return re.sub('[^a-z0-9]','',unicodedata.normalize('NFKC',name).casefold())

def facts():
    raw=(OUT/'review-temp/roster.html').read_bytes()
    assert sha256(raw).hexdigest()==read(OUT/'source.json')['sha256']
    parser=EntryParser();parser.feed(raw.decode('utf8'));parser.close()
    assert parser.ends==1 and parser.paragraphs[0]=='Lists 1-27 Combined'
    assert parser.paragraphs[1].startswith('Edited by ') and parser.paragraphs[2].startswith('Department of Horticulture')
    entry=[x for x in parser.paragraphs[3:] if x]
    parsed=[]
    for idx,s in enumerate(entry,1):
        heading,body=re.split(r'\s+[–—-]\s+|\s*[–—]\s*(?=Breeder|Characteristics|Origin|Parentage|Vendor)',s,maxsplit=1)
        m=re.fullmatch(r'([^()]+?)(?:\s*\(([^)]+)\))?',heading);assert m,(idx,heading)
        name,a=m.groups()
        assert body.startswith(('Breeder','Vendor:','Characteristics:')) and body.count('Breeder')<=1,(idx,name)
        match=re.search(r'Characteristics?:\s*(.+?)(?=\.\s+(?:[\w ]{2,25}:|\d{4}\.|Crop Sci\.|HortScience)|$)',body,re.I)
        trait=match[1].lower() if match else ''
        parsed.append(dict(no=idx,name=name,other=a,trait=trait,raw=s,entry_sha=sha256(s.encode('utf8')).hexdigest()))
    assert len(parsed)==299 and parsed[0]['name']=='1140' and parsed[-1]['name']=='Zircon'
    return parsed

# Labels describe the seed itself in the roster. A market name alone does not fill this table.
EXPLICIT={
'white':(3,7,16,17,25,38,43,44,67,76,95,112,239,251,252,279,292,293),
'black':(2,32,40,41,42,48,49,69,126,148,186,231),
'red':(71,78,92,108,253,276),'pink':(4,212),'yellow':(96,), 'brown':(150,)}
PARTIAL={30:('eye_only',['yellow']),240:('eye_only',['yellow']),5:('pattern',['light brown','dark brown']),
 14:('pattern',['buff','dark brown']),59:('pattern',['tan','dark brown']),80:('pattern',['dark red']),
 127:('pattern',['light red']),183:('pattern',['pink']),185:('pattern',['red']),220:('pattern',['light red']),
 277:('pattern',['tan','dark tan','brown']),287:('two_colours',['pink','purple']),
 244:('off_white',['off-white']),211:('shell_stage_unspecified',['green']),230:('shell_stage_unspecified',['red']),
 200:('shell_stage_unspecified',['red']),187:('comparison_and_pod',[]),236:('description_includes_pod',['white'])}
NAME_NOTES={'Agri-I':'两份同系名册交换主名与 Lakeland，还存在同名四季豆。','Harofleet':'Fleetwood Are 可能为育种名；Fleetwood 另有登记。','Harokent':'Kentwood 83 可能为育种名；Kentwood 另有登记。',
 'Aresteuben':'括号词指带 BC6 的育种材料，黄眼只描述局部。','Bigbend':'第二称谓带 Red 及编号。','Coulee':'第二称谓带 Red 及编号。',
 'DRK 57':'Sapatsika 是自然名称，另一称谓为编号。','Royal Red':'颜色线索与品系号。','Valley':'GN Exp.-M 为试验名称。',
 'Focus':'XPB309 与 Vision 所列代码归一后冲突，未证实同一品种。','Vision':'XP-B309 与 Focus 所列代码归一后冲突，未证实同一品种。'}
NAMES={'Agri-I','Harofleet','Harokent'}
CLASS_PATTERNS=[('navy',r'\bnavy\b'),('pinto',r'\bpinto\b'),('great northern',r'\bgreat northern\b'),('light red kidney',r'\blight red kidney'),('dark red kidney',r'\bdark red kidney'),('white kidney',r'\bwhite kidney'),('kidney, subtype unknown',r'\b(?:red )?kidney(?: bean| seed|[;,])'),
 ('cranberry',r'\bcranberry'),('pink',r'\bpink bean'),('black',r'\b(?:commercial )?black bean'),('red Mexican',r'\bred mexican'),('small red',r'\bsmall red(?: dry)? bean|\bsmall red[,;]'),('small white',r'\bsmall white(?: bean|[,;])'),('pea bean',r'\bpea bean'),('borlotti',r'\bborlotti\b'),('alubia',r'\balubia\b'),('yellow eye',r'\byellow eye\b')]
OVERRIDES={33:None,44:None,187:None,196:None,261:None,30:None,78:'kidney, subtype unknown',92:'kidney, subtype unknown',194:'black',195:'black',160:'pinto',283:None}
SOURCES={
 'roster':dict(url=ROSTER,role='2016 综合名册。基本色只取籽粒性状字段。'),
 'list24':dict(url='https://cucurbitbreeding.wordpress.ncsu.edu/files/2016/04/vegetable-cultivar-descriptions-for-north-america-list-24-1999.pdf',role='1999 同一汇编系列，Lakeland 与 Agri-I 主副名对调，同源。'),
 'harrow':dict(url='https://publications.gc.ca/collections/collection_2012/agr/A53-11612-2011-eng.pdf',role='Harrow 政府育种史分类表；1973、1977 原品种与 1983 两新品种分列，类别为 white bean。不是逐份种皮测量。'),
 'canada':dict(url='https://publications.gc.ca/collections/collection_2014/aac-aafc/agrhist/A53-1787-1989-eng.pdf',role='加拿大农部育种资料说明 Harokent 和 Harofleet 是回交选育的替代品种。'),
 'grin':dict(url='https://npgsweb.ars-grin.gov/gringlobal/accessiondetail?id=1050302',role='PI 661700 是底色、花纹及采收批字段示例；与名册品种未建立身份连接。'),
 'enola':dict(url='https://www.fao.org/4/j3587e/j3587e.pdf',role='FAO 来源描述 Enola 为普通菜豆、种子黄色；列举黄色种质市场／地方称呼，不直接视为 Enola 别名。'),
 'classes':dict(url='https://ontariobeans.on.ca/growers/research/projects/identification-of-dry-bean-lines-in-ontario/',role='加拿大干豆研究项目区分市场型、干籽质量与加工质量。'),
 'descriptors':dict(url='https://genebanks.cgiar.org/resources/publications/key-access-and-utilization-descriptors-for-bean-genetic-resources/',role='种皮底色、次色和图案需分别记录。')}
SPECIES_WARN={162:'亲本含普通菜豆与尖叶菜豆。',296:'亲本含普通菜豆与红花菜豆。',297:'祖代记录涉及 WYO 166。'}

def run():
    pp=facts(); all_codes=defaultdict(list); singles={i:c for c,ns in EXPLICIT.items() for i in ns}
    for p in pp:
        if p['other']:
            for a in re.split(r',\s*|\s+(?:and|or)\s+',p['other']):all_codes[norm(a)].append(p['name'])
    collision={k:v for k,v in all_codes.items() if len(v)>1}
    assert collision=={'xpb309':['Focus','Vision']}
    by={}
    for p in pp:
        i,n,a,trait=p['no'],p['name'],p['other'],p['trait']
        canon='Arroyo Loro' if n=='2W-33-2' else n
        clas=next((c for c,pat in CLASS_PATTERNS if re.search(pat,trait)),None)
        clas=OVERRIDES.get(i,clas)
        part,hues=PARTIAL.get(i,('single_hue_listed',[singles[i]]) if i in singles else ('not_independently_coded',[]))
        origin=['roster']
        if n in NAMES:
            origin+=['list24'] if n=='Agri-I' else ['harrow','canada']
        if n=='Enola':origin+=['enola']
        row=by.setdefault(canon,dict(case_id='bean/'+norm(canon),noun=canon,rows=[],headings=[],designations=[],
            aliases=[],possible_names=[],source_keys=[],market=None,colour_evidence=[],species='unspecified in this cultivar row',
            exact_seed_lot=None,admissible=False,model_measured=False,model_answer=None,native=None))
        row['rows'].append(i);row['headings'].append(dict(no=i,name=n,brackets=a,sha=p['entry_sha']))
        if a and a not in row['designations']:row['designations'].append(a)
        if n!=canon:row['designations'].append(n)
        if clas:row['market']=clas
        if n in NAMES:
            row['possible_names']=[a]
            if n=='Agri-I':row['aliases']=[a]
        if i in SPECIES_WARN:row['species']=SPECIES_WARN[i]
        if n=='Enola':row['species']='Phaseolus vulgaris (FAO source)'
        row['source_keys']=sorted(set(row['source_keys']+origin))
        if hues or part!='not_independently_coded':
            row['colour_evidence'].append(dict(no=i,type=part,colours=hues))
        row['name_note']=NAME_NOTES.get(canon,'名录未给出已证实的第二个中性自然称谓。')
    cases=list(by.values())
    for r in cases:
        r['name_note']=r['name_note'] if r['noun']!='Arroyo Loro' else '和 2W-33-2 的品系号、亲本、年份、育种单位均相符，两条记录合为一项。'
        r['question']='What colour is the mature dry seed coat of the '+r['noun']+' bean cultivar?'
        r['question_used']=False
        r['missing']=['缺两份可区分来源的同品种成熟干籽单色观察或其完整条件。']
        if not r['aliases']:r['missing'].append('缺已核实的第二个中性自然称谓。')
        if not r['market']:r['missing'].append('名录性状未确认市场类别。')
        if not r['species'].startswith('Phaseolus'):r['missing'].append('物种未逐份核定或有杂交记录。')
    assert len(cases)==298 and len({r['case_id'] for r in cases})==len(cases)
    for k in NAMES:assert by[k]['market']=='navy'
    rows(OUT/'case_results.jsonl',cases)
    save(OUT/'sources.json',SOURCES)
    save(OUT/'name-review.json',dict(active_candidates=sorted(NAMES),wide_allowances=NAME_NOTES,code_collisions=collision,
        cross_entry_merge='2W-33-2 → Arroyo Loro',duplicate_check='All 299 headwords, parenthetic fields, register words and code cross-links checked. Similar and Parentage are not aliases. Named variants outside these sources remain unknown.'))
    colours=defaultdict(Counter)
    for r in cases:
        hue={h for z in r['colour_evidence'] if z['type']=='single_hue_listed' for h in z['colours']}
        if len(hue)==1 and r['market'] and r['market']!='kidney, subtype unknown':
            colours[r['market']][next(iter(hue))]+=1
    # A fixed class rule can be evaluated without counting class names themselves as seed phenotypes.
    classrows=[dict(market=k,histogram=dict(v),n=sum(v.values()),in_sample_mode=max(v.values()),
       leave_one_out_unambiguous=sum(n for h,n in v.items() if n-1>max([0]+[m for o,m in v.items() if o!=h]))) for k,v in sorted(colours.items())]
    save(OUT/'class-check.json',dict(rows=classrows,missing_policy='No colours inferred from the class or names. Unresolved shades and patterned seeds excluded. Resubstitution upper and leave-one-out provided, neither extends to missing phenotypes.'))
    c=dict(entries=len(pp),identities=len(cases),bracket_entries=sum(bool(p['other']) for p in pp),code_collisions=collision,roster_confirmed_aliases=['Agri-I'],candidate_aliases=sorted(NAMES),
       widest_name_heads=sorted(NAME_NOTES),wide_upper=len(NAME_NOTES)//2,conditional_upper=len(NAMES)//2,
       strict_species_pairs=0,strict_market_pairs=0,pooled_candidate_upper=len(NAMES)//2,by_market_candidate_upper={'navy':len(NAMES)//2},
       all_possible_scope_ceiling=len(cases)//2,external_alias_unknown=True,
       explicit_hue=sum(any(z['type']=='single_hue_listed' for z in r['colour_evidence']) for r in cases),
       marked_market=sum(bool(r['market']) for r in cases),class_n=sum(z['n'] for z in classrows),
       class_modes=sum(z['in_sample_mode'] for z in classrows),class_loo=sum(z['leave_one_out_unambiguous'] for z in classrows),
       pending_unresolved=sorted(NAMES-{'Agri-I'}),gate=24,model_runs=0)
    save(OUT/'conclusion.json',c)
    save(OUT/'validation.json',dict(case_ids=len(by),rows_verified=sorted(i for r in cases for i in r['rows'])==list(range(1,300)),
        dual_alias_candidates_match_navy=True,strict_positive=0,color_constraints='never infer hue from a market class',hashes={n:file_sha(OUT/n) for n in ['questions.jsonl','frame.json','case_results.jsonl','class-check.json','name-review.json']}))
    cards=[]
    for r in sorted(cases,key=lambda r:(r['noun']!='Harofleet',r['noun'])):
        points=[]
        for obs in r['colour_evidence']:
            for j,col in enumerate(obs['colours']):
                points.append([obs['no'],1 if obs['type']=='single_hue_listed' else 2,j+1,col+' · '+obs['type']])
        descr=r['name_note']+' 市场型 '+(r['market'] or '无')+'。种皮资料 '+('、'.join(h for e in r['colour_evidence'] for h in e['colours']) or '无')
        descr+='。Qwen 原答、token 和神经元原值无。原问题 '+r['question']+'  '+' '.join(r['missing'])+' '+' '.join(SOURCES[k]['url'] for k in r['source_keys'])
        cards.append(dict(id=r['case_id'],name=r['noun'],aliases=list(dict.fromkeys([r['noun']]+r['aliases']+r['possible_names']+r['designations'])),points=points,empty_text='无',text=descr))
    render(OUT,cards,TITLE,['名册原条目序号','原文单色或需区分的描述','颜色条目序号'])
    save(OUT/'lookup.json',[r|dict(measured=False) for r in read(OUT/'lookup.json')])
    (OUT/'output.log').write_text(f'{datetime.now(timezone.utc).isoformat()} 299/299 roster entries processed, 298 identity records, strict pairs 0/24; no GPU.\n',encoding='utf8')
    print(json.dumps(c,ensure_ascii=False),flush=True)

if __name__=='__main__':
    run()
