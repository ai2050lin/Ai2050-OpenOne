"""Measure whether surface colour and powder streak distinguish unprompted mineral identities."""
from collections import Counter,defaultdict
from html.parser import HTMLParser
from itertools import combinations
from pathlib import Path
from urllib.parse import urlencode,urlparse
from urllib.request import Request,urlopen
import csv,hashlib,json,re,sys,unicodedata
from dual_name_identity_colour import D as ALIASES, ROOT, COLORS, exposure, checked_dir, read, save, file_sha, digest, write, validate_plan, Client
from deploy.test_archive_client import runtime_identity

OUT=ALIASES.parent/'mineral_streak_source_v1'
ENTRY=Path(__file__).resolve()
KEY='https://msaweb.org/mineral-id-key/'
REG=ALIASES.parent/'real_object_color_shared_units_v1/minerals/rruff-2019.csv'
METHOD='msa-real-streak-surface-pairs.v1'
WHY='首次区分旧矿物外观猜色与同一实体的条痕粉末色，普查完整 MSA 鉴定表与 RRUFF 结构组，再数外观同色、条痕异色的全新实体配对。'
RULE=dict(source='Mineralogical Society of America Mineral ID Key. Extract only data tables containing literal Color/Colour, Streak and Name columns. Require one distinct Mindat mineral link label in the Name cell, an exact normalized unique name in the 2019 RRUFF/IMA registry, approved or grandfathered status and identifiable structural group. Duplicates of a species are the same identity. Archive derived colour sets/unsupported-field flags, source table/row indices and individual field hashes, source URL/SHA rather than republishing source prose.',
    measure='Separate surface and streak fields. Extract all eleven basic hues incl grey and explicit -ish terms, require no unrecognized words to call a field fully parsed. One singleton per field across every entry for that species. Do not force mixed descriptions into a single hue, or count scratched white porcelain as mineral powder. Compare the same strict external surface hue to a different strict powder hue within registry structural group; also report unconstrained-by-group figures. Count groups, entities, and pairs. Single source catalogue designations, not physical specimens or frequencies. A match cannot establish universal colour.',
    exposure='Remove names or registry identity found among prior recorded or reserved prompts, plus the two legacy hand-specimen plans and Phase 3174 prompts. Retain exclusions. Keep full material so one may see within-species surface/streak differences and matching exclusions. Unknown group or ambiguity prevents strict pairing. Exclude colour-bearing names. Entire structural groups split by fixed digest.',
    gate='No GPU in source audit. Future confirmatory identity contrast needs >=12 independent structural groups in each split, each with a previously unprompted pair, equal supported surface colour, different singleton streak, and corroboration by a separately traceable source. If bulk of cases have white/black streak, report per-hue support. No new group and no corroboration may be inferred from a table being repeated.')

class Tables(HTMLParser):
    def __init__(self):
        super().__init__();self.stack=[];self.tables=[]
    def handle_starttag(self,tag,attrs):
        if tag=='table':
            t=dict(rows=[],row=None,cell=None,link=None);self.stack.append(t);self.tables.append(t);return
        if not self.stack:return
        t=self.stack[-1]
        if tag=='tr':t['row']=[];t['rows'].append(t['row']);t['cell']=None
        elif tag in ('td','th') and t['row'] is not None:
            t['cell']=dict(parts=[],links=[]);t['row'].append(t['cell']);t['link']=None
        elif tag=='a' and t['cell'] is not None:
            t['link']=[dict(attrs).get('href',''),[]];t['cell']['links'].append(t['link'])
        elif tag=='br' and t['cell'] is not None:t['cell']['parts'].append(' ')
    def handle_data(self,data):
        if self.stack:
            t=self.stack[-1]
            if t['cell'] is not None:t['cell']['parts'].append(data)
            if t['link'] is not None:t['link'][1].append(data)
    def handle_endtag(self,tag):
        if not self.stack:return
        t=self.stack[-1]
        if tag=='table':self.stack.pop()
        elif tag=='tr':t['row']=None;t['cell']=None;t['link']=None
        elif tag in ('td','th'):t['cell']=None;t['link']=None
        elif tag=='a':t['link']=None

def fold(s):return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())
def text(cell):return ' '.join(''.join(cell['parts']).split())

HUES={w:w for w in COLORS}|dict(grey='gray',greyish='gray',grayish='gray',blackish='black',whitish='white',yellowish='yellow',reddish='red',greenish='green',bluish='blue',brownish='brown',purplish='purple',pinkish='pink',orangish='orange')
MODS=set('dark light pale very dull bright deep medium metallic steel lead iron tin rust indian cherry shades shade of to or and from'.split())
def field(s):
    words=re.findall('[a-z]+',fold(s));cs=sorted({HUES[w] for w in words if w in HUES})
    return dict(colors=cs,parsed=bool(cs) and all(w in HUES or w in MODS for w in words),hash=hashlib.sha256(s.encode()).hexdigest())

def intake(token):
    checked_dir(OUT,40*2**20,operation='矿物条痕与外观来源登记');client=Client(token_file=token);hits=[]
    for k,t in [('method',METHOD),('q','矿物'),('q','条痕'),('q','矿粉')]:
        v=client.request('/runs?'+urlencode({k:t,'limit':40}));hits.append(dict(key=k,term=t,total=v['total'],items=[dict(id=x['id'],title=x.get('title') or x.get('plan',{}).get('title'),reason=x.get('reason')) for x in v['items']]))
    assert hits[0]['total']==0
    prev={}
    for f in ['real_object_color_shared_units_v1','mineral_full_answer_v1']:
        ack=read(OUT.parent/f/'closeout.json');ret=client.request('/runs/'+ack['run']+'/receipt?verify=true');assert ret['readback_verified'] and ret['receipt_sha256']==ack['receipt']
        qs=Path(ack['work'])/'questions.jsonl';assert file_sha(qs)==next(a['sha256'] for a in ret['artifacts'] if a['name']=='questions.jsonl')
        prev[f]=dict(id=ack['run'],receipt=ack['receipt'],questions=str(qs.relative_to(ROOT)),sha=file_sha(qs))
    assert file_sha(REG)==read(OUT.parent/'mineral_full_answer_v1/references.json')['registry_sha']
    save(OUT/'history.json',dict(hits=hits,parents=prev,new_validation=WHY,usgs_access='Publisher release catalog API responded HTTP 403; no spectral data ingested. The present source concerns streak and surface facts, no spectra.'))
    print([(r['term'],r['total']) for r in hits],flush=True)

def acquire():
    assert (OUT/'history.json').is_file()
    with urlopen(Request(KEY,headers={'User-Agent':'AI2050 mineral source reproducibility'}),timeout=35) as resp:
        assert urlparse(resp.geturl()).hostname in ['msaweb.org','www.msaweb.org'];data=resp.read(8*2**20+1)
    assert len(data)<8*2**20
    parser=Tables();parser.feed(data.decode('utf8'));rows=[]
    for ti,t in enumerate(parser.tables):
        cols=None
        for ri,row in enumerate(t['rows']):
            cs=[text(c) for c in row];lower=[fold(v) for v in cs]
            if 'streak' in lower and 'name' in lower and 'color' in lower:
                cols=[lower.index(k) for k in ['name','color','streak']];continue
            if not cols or len(row)<=max(cols):continue
            ni,ai,si=cols
            names=sorted({fold(''.join(char)) for url,char in row[ni]['links'] if (urlparse(url).hostname or '').lower() in ('mindat.org','www.mindat.org') and ''.join(char).strip()})
            rows.append(dict(case_id=f'MSA/{ti}/{ri}',table=ti,row=ri,names=names,surface=field(cs[ai]),streak=field(cs[si])))
    assert rows and any('hematite' in r['names'] for r in rows)
    write(OUT/'facts.jsonl',rows);save(OUT/'source.json',dict(url=KEY,sha=hashlib.sha256(data).hexdigest(),bytes=len(data),tables=len(parser.tables),facts=file_sha(OUT/'facts.jsonl'),registry=file_sha(REG)))
    print('source fields prepared',len(rows),flush=True)

def register(token):
    src=read(OUT/'source.json');hist=read(OUT/'history.json')
    qs=[dict(case_id=r['case_id'],names=r['names'],table=r['table'],row=r['row']) for r in map(json.loads,(OUT/'facts.jsonl').read_text(encoding='utf8').splitlines())];write(OUT/'questions.jsonl',qs)
    qsha=file_sha(OUT/'questions.jsonl');s=file_sha(ENTRY);orig=read(ALIASES/'protocol.json');prior=hist['parents']['mineral_full_answer_v1']['id']
    p=orig|dict(title='同外观的矿物是否有不同粉末条痕：按结构组定位参照',objective=WHY,hypothesis=RULE['measure'],principle=RULE['source'],criteria=RULE['gate'],alternatives=RULE['exposure'],entrypoint_sha256=s,family_ids=['real-object-color','mineral-streak-reference'],
       dataset=dict(id='msa-key-versus-hand-specimen',revision='1',case_count=len(qs),content_sha256=src['facts'],split_manifest_sha256=digest(RULE),exposure=RULE['exposure']),
       acquisition=dict(model_id='MSA published mineral key, laboratory property references',model_snapshot=src['sha'],tokenizer_sha256=digest(HUES),inputs_sha256=qsha,code_sha256=s,environment_sha256=digest(runtime_identity()),seed=3175,precision='named source colour sets and original field hashes',generation=dict(model_forward=False),capture=dict(layers=['source properties'],readouts=['surface','powder streak'],boundary='exact published table and cell identity')),
       analysis=dict(method_version=METHOD,code_sha256=s,scoring_sha256=digest(RULE),selection=dict(rules=RULE,source=src,history=file_sha(OUT/'history.json'),hues=HUES,modifiers=sorted(MODS)),required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(p);client=Client(token_file=token);pf=client.preflight(p);assert not any(x['suggestion']=='reuse_results' for x in pf['matches'])
    save(OUT/'preflight.json',pf);save(OUT/'protocol.json',p);reg=client.start(pf,'mineral-streak-'+digest(p)[:19],'new_acquisition',WHY,prior);save(OUT/'registration.json',reg);print(reg['id'],flush=True)

def measure():
    p=read(OUT/'protocol.json');assert file_sha(ENTRY)==p['entrypoint_sha256'] and read(OUT/'registration.json')['state']=='running' and file_sha(OUT/'facts.jsonl')==p['dataset']['content_sha256']
    expected=read(OUT/'source.json');assert file_sha(REG)==expected['registry']
    lookup=defaultdict(list)
    with REG.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):lookup[fold(r['Mineral Name'])].append(r)
    facts=[json.loads(l) for l in (OUT/'facts.jsonl').read_text('utf8').splitlines()]
    by=defaultdict(list);ambiguous=[]
    for r in facts:
        if len(r['names'])==1:by[r['names'][0]].append(r)
        else:ambiguous.append(r['case_id'])
    seen,_,_=exposure(set(by))
    for rel in read(OUT/'history.json')['parents'].values():
        for line in (ROOT/rel['questions']).read_text('utf8').splitlines():
            q=json.loads(line);seen.add(fold(q.get('noun','')))
    for q in (ALIASES/'model/questions.jsonl').read_text('utf8').splitlines():
        seen.add(fold(json.loads(q)['noun']))
    records=[]
    for n,ls in sorted(by.items()):
        reg=lookup[n];reasons=[];group=None
        if len(reg)==1 and re.search('Approved|Grandfathered',reg[0]['IMA Status'],re.I):
            group=fold(reg[0]['Structural Groupname']);group=group if group and 'not in' not in group else None
        if not group:reasons.append('no single approved registry group')
        if n in seen:reasons.append('previously measured or prepared name')
        if set(re.findall('[a-z]+',n)) & set(HUES):reasons.append('colour-bearing name')
        vals={}
        for k in ['surface','streak']:
            cs=sorted({v for r in ls for v in r[k]['colors']});ok=all(r[k]['parsed'] for r in ls) and len(cs)==1
            vals[k]=dict(colors=cs,single=cs[0] if ok else None)
            if not ok:reasons.append(k+' mixed, missing or unsupported')
        stage=('discovery' if int(digest(['streak-3175',group])[:8],16)%5<3 else 'confirm') if group else None
        records.append(dict(case_id=n,name=n,group=group,stage=stage,reasons=reasons,refs=[r['case_id'] for r in ls],**vals))
    pairs=[];good=[r for r in records if not r['reasons']]
    for a,b in combinations(good,2):
        if a['surface']['single']==b['surface']['single'] and a['streak']['single']!=b['streak']['single']:
            pairs.append(dict(a=a['name'],b=b['name'],same_group=a['group']==b['group'],group=a['group'] if a['group']==b['group'] else None,stage=a['stage'] if a['group']==b['group'] else None))
    strict=[r for r in pairs if r['same_group']]
    write(OUT/'case_results.jsonl',records);write(OUT/'pairs.jsonl',pairs)
    save(OUT/'conclusion.json',dict(run=read(OUT/'registration.json')['id'],state='completed',rows=len(facts),ambiguous_rows=ambiguous,distinct_single_name_entities=len(records),eligible=len(good),unambiguous_streak=sum(bool(r['streak']['single']) for r in records),strict_streak_hist=dict(Counter(r['streak']['single'] for r in records if r['streak']['single'])),strict_name_surface_and_streak=sum(bool(r['streak']['single'] and r['surface']['single']) for r in records),same_surface_pairs=len(pairs),same_group_pairs=len(strict),independent_groups={s:len({r['group'] for r in strict if r['stage']==s}) for s in ['discovery','confirm']},second_source_coverage=None,model_forwards=0))
    print(read(OUT/'conclusion.json')|dict(ambiguous_rows=len(ambiguous)),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='intake':intake(sys.argv[2])
    elif sys.argv[1]=='acquire':acquire()
    elif sys.argv[1]=='register':register(sys.argv[2])
    elif sys.argv[1]=='measure':measure()
