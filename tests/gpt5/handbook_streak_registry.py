"""A frozen structural-group sample of Handbook macroscopic colour and powder streak records."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed
from itertools import combinations
from pathlib import Path
from urllib.error import HTTPError,URLError
from urllib.request import Request,urlopen
import csv,hashlib,io,json,re,sys,time,unicodedata
from threading import Event
from mineral_streak_reference import OUT as MSA, REG, ALIASES, ROOT, COLORS, HUES, fold, checked_dir, digest, file_sha, read, save, write, exposure, Client, validate_plan, runtime_identity
from bird_part_measure import CUES
try:
    import pypdf
except ModuleNotFoundError:
    bundled=Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/python/Lib/site-packages'
    if not (bundled/'pypdf/__init__.py').is_file():raise
    sys.path.append(str(bundled))
    import pypdf
from pypdf import PdfReader
OUT=MSA.parent/'handbook_streak_registry_v1'
ENTRY=Path(__file__).resolve()
METHOD='handbook-streak-structural-group.v1'
WHY='在 RRUFF/IMA 结构组中预选成组矿名，直接读取手册的条痕和表色，并与独立编制的鉴定表逐字段交叉核对。首次分别检查同外观同结构组异条痕，以及同一物种外观/粉末互斥。'
RULE=dict(
 sample='Start with every RRUFF 2019 unique accepted/grandfathered mineral name with an ASCII alphabetic or hyphenated simple slug and a nonempty real structural group. Add all prior MSA Key single-link identities meeting these registry conditions as a targeted corroboration stratum. Independently hash-rank eligible structural groups of at least two names; sample up to 144 groups and up to 4 names per group, prioritising a previously verified Handbook PDF existing (never its colour), then frozen hash. Join strata by identity. Keep the denominator, unselected groups, overlap and nonresponse distinct. No claim of simple random mineral sampling. Preserve earlier prompt exposures and freeze previously used or sealed structural groups from the earlier mineral protocols as flags.',
 source='At most one open published Handbook PDF per name, PDF pages in memory only. Use original mineral title check and separately locate Color and Streak fields. Save document hash, URL, text-field hash, primary hue alternatives, any hue modifiers, complete or unresolved flags, never mirror a PDF. Record nonresponse. Compare to every prior recorded MSA Key field for independently compiled source agreement; common publisher and reused literature do not imply independent specimens.',
 score='Split explicit alternative expressions on commas, and, or, through and to. For each segment require final unambiguous basic hue with only frozen shade modifiers before it. Compound shade of another hue retained as compound, never counted as a list of two equally acceptable single colours. Optical, oxidation or condition-dependent clauses cannot supply normal bulk answers. Ignore following semicolon segments only when each is explicitly an optical-microscopy remark. Retain unresolved and partially recognized fields. Strict single means one clean basic hue without compound hue, set means 1..3 fully parsed unqualified basic hues, distinct singleton and set planes. No frequency inferred from a colour list.',
 groups='Split by the previous frozen mineral-streak structural group digest. Filter previously prepared names and transparent colour morphemes. Report previously exposed groups separately. Enumerate same-group, same-single-surface/different-single-streak contrasts and separate same-group identical surface sets with disjoint streak sets. Report the counts also after corroboration in MSA; different documents do not count as physical replications. Examine new names with disjoint surface/streak answer sets as a separate within-identity state test; one representative per structural group.',
 gate='Strict four-condition identity route requires 12 independent groups on each side with separately corroborated same-surface/different-streak pairs. A distinct descriptive within-identity state task may use up to 32 discovery groups if >=12 new-identity groups with singleton, mutually different surface and streak colours; require at least two different powder hues each represented in >=3 groups, including >=3 groups with nonwhite powder. Independent validation additionally needs corresponding reserve capacity at the same thresholds and both discovery wordings to meet a separately frozen behaviour gate. Single-publication species are marked source-limited; do not use them to upgrade to a real-world causal path. No head or neuron experiments at the material stage.')
SHADE=set('light dark pale deep medium bright dull very rich pure intense metallic moderate moderately rather slightly shades of from nearly almost iron steel lead tin'.split())
CHROMA={'rust':'red','cherry':'red','brick':'red','carmine':'red','scarlet':'red','grass':'green','emerald':'green','olive':'green','lemon':'yellow','sulfur':'yellow','sulphur':'yellow','sky':'blue','azure':'blue','silver':'gray','silvery':'gray','copper':'brown','golden':'yellow'}
OPTIC=r'transmitted|reflected|polished|section|anisotrop|pleochro'
BACKOFF=Event()

def rows(f):return [json.loads(s) for s in f.read_text('utf8').splitlines()]
def prereg(token):
    checked_dir(OUT,320*2**20,operation='冻结手册结构组条痕样本');h=read(OUT/'history.json')
    assert file_sha(REG)==h['registry'] and not any(x['total'] for x in h['hits'][:2])
    with REG.open(encoding='utf-8-sig',newline='') as f:reg=list(csv.DictReader(f))
    totals=Counter(fold(r['Mineral Name']) for r in reg);by=defaultdict(list);names={}
    for r in reg:
        n=fold(r['Mineral Name']);g=fold(r['Structural Groupname'])
        if totals[n]!=1 or not re.fullmatch('[a-z]+(?:-[a-z]+)*',n) or not g or 'not in' in g or not re.search('Approved|Grandfathered',r['IMA Status'],re.I):continue
        by[g].append(n);names[n]=g
    sources=[MSA.parent/'mineral_full_answer_v1/references.json',REG.parent/'inventory.json']
    known=set()
    for f in sources:
        o=read(f)
        for v in o.get('items',o.get('rows',[])):
            if v.get('sha256') and not str(v.get('status','')).startswith(('missing','unavailable')):known.add(v['name'])
    groups=sorted((g for g in by if len(by[g])>=2),key=lambda g:digest(['group3176',g]))[:144]
    draw={n for g in groups for n in sorted(by[g],key=lambda n:(n not in known,digest(['name3176',n])))[:4]}
    key={r['name'] for r in rows(MSA/'case_results.jsonl')}&names.keys()
    selected=draw|key;seen,_,history=exposure(set(names));oldgroups=set()
    for k in ('hand','forms'):
        src=h['parents'][k];f=ROOT/src['work']/'questions.jsonl';assert file_sha(f)==src['files']['questions.jsonl']
        for q in rows(f):
            n=fold(q.get('noun',''));seen.add(n)
            if n in names:oldgroups.add(names[n])
    for q in rows(ALIASES/'model/questions.jsonl'):seen.add(fold(q['noun']))
    qs=[]
    for n in sorted(selected):
        g=names[n];qs.append(dict(case_id=n,group=g,random_group_sample=n in draw,msa_overlap=n in key,known_pdf=n in known,old_name=n in seen,old_group=g in oldgroups,colour_cue=any(c in n for c in CUES if len(c)>=4) or n in CUES,stage='discovery' if int(digest(['streak-3175',g])[:8],16)%5<3 else 'confirm',url='https://www.handbookofmineralogy.org/pdfs/'+n+'.pdf'))
    write(OUT/'questions.jsonl',qs);qsha=file_sha(OUT/'questions.jsonl');code=file_sha(ENTRY)
    save(OUT/'frame.json',dict(registry_rows=len(reg),registry_unique_eligible_names=len(names),registry_groups=len(by),eligible_group_frame=sum(len(li)>=2 for li in by.values()),sample_groups=groups,draw=len(draw),key=len(key),both=len(draw&key),total=len(qs),prior_hashes={f.name:file_sha(f) for f in sources},exposure=history))
    old=read(MSA/'protocol.json')
    cfg=dict(rules=RULE,pdf_parser=pypdf.__version__,frame=file_sha(OUT/'frame.json'),registry=h['registry'],data_reuse=file_sha(MSA/'case_results.jsonl'),hues=HUES,chroma=CHROMA,shades=sorted(SHADE),history=file_sha(OUT/'history.json'))
    p=old|dict(title='大名录结构组抽样：矿物条痕、外观色域和颜色冲突',objective=WHY,hypothesis=RULE['groups'],criteria=RULE['gate'],principle=RULE['source'],alternatives=RULE['score'],entrypoint_sha256=code,
       dataset=dict(id='hom-rruff-streak-and-surface',revision='1',content_sha256=qsha,case_count=len(qs),split_manifest_sha256=digest([(q['case_id'],q['stage']) for q in qs]),exposure=RULE['sample']),
       acquisition=dict(model_id='Published Handbook reference and RRUFF registry (CPU)',model_snapshot=h['registry'],tokenizer_sha256=digest([HUES,CHROMA,sorted(SHADE)]),inputs_sha256=qsha,code_sha256=code,environment_sha256=digest(runtime_identity()),seed=3176,precision='original document hashes and typed colour sets',generation=dict(model_forward=False,workers=3),capture=dict(layers=['external publication'],readouts=['hand specimen','powder streak'],boundary='verified title, printed optical properties and distinctive Streak field separately')),
       analysis=dict(method_version=METHOD,code_sha256=code,scoring_sha256=digest(RULE),selection=cfg,required_artifact_roles=['questions','results','case_results','evidence']))
    validate_plan(p);cl=Client(token_file=token);pf=cl.preflight(p);assert not any(r['suggestion']=='reuse_results' for r in pf['matches'])
    save(OUT/'preflight.json',pf);save(OUT/'protocol.json',p);save(OUT/'registration.json',cl.start(pf,'handbook-streak-'+digest(p)[:19],'new_acquisition',WHY,h['parents']['prior_streak']['run']))
    print(read(OUT/'registration.json')['id'],len(qs),'minerals')

def colour(raw,bulk):
    source=' '.join(raw.split()).strip(' .');val=fold(source);clauses=val.split(';')
    optical=bulk and len(clauses)>1 and all(re.search(OPTIC,c) for c in clauses[1:])
    if optical:val=clauses[0]
    unknown=False;heads=set();mods=set()
    for part in re.split(r'[,;]|\b(?:or|and|to|through)\b',val):
        ws=re.findall('[a-z]+',part)
        if not ws or ws[-1] not in HUES:unknown=True;continue
        h=HUES[ws[-1]];heads.add(h)
        for w in ws[:-1]:
            if w in HUES or w in CHROMA:
                c=HUES.get(w,CHROMA.get(w))
                if c!=h:mods.add(c)
            elif w not in SHADE:unknown=True
    complete=bool(heads) and not unknown and not re.search(OPTIC,val)
    return dict(field_sha=hashlib.sha256(source.encode()).hexdigest(),heads=sorted(heads),modifiers=sorted(mods),complete=bool(complete),accepted=sorted(heads) if complete and not mods and len(heads)<=3 else [],ignored_optical_tail=bool(optical))

def request_one(q):
    base=dict(name=q['case_id'],url=q['url'])
    for attempt in range(3):
        if BACKOFF.is_set():return base|dict(status='not requested after publisher rate limit')
        try:
            with urlopen(Request(q['url'],headers={'User-Agent':'AI2050 scientific mineral property research'}),timeout=15) as stream:b=stream.read(3000001)
            if len(b)>3000000 or not b.startswith(b'%PDF'):return base|dict(status='not bounded PDF')
            s=unicodedata.normalize('NFKC',' '.join(PdfReader(io.BytesIO(b)).pages[0].extract_text().split()))
            base.update(pdf_sha=hashlib.sha256(b).hexdigest(),bytes=len(b))
            if not re.search(r'\b'+re.escape(q['case_id'])+r'\b',s[:160],re.I):return base|dict(status='title mismatch')
            for k,pattern in [('surface',r'\bColou?r\s*:\s*(.*?)\s*(?:Streak|Luster|Lustre|Optical Class|Reflectance|Absorption)\s*:'),('streak',r'\bStreak\s*:\s*(.*?)\s*(?:Luster|Lustre|Optical Class|Reflectance|Color|Hardness|Optical Properties|Pleochroism|Absorption|Anisotropism|Dispersion|X-ray Powder Pattern)\s*:')]:
                m=re.search(pattern,s,re.I)
                if m and len(m[1])<=600:base[k]=colour(m[1],k=='surface')
            return base|dict(status='identified')
        except HTTPError as e:
            if e.code==429:
                BACKOFF.set();return base|dict(status='rate limited')
            if e.code<500 or attempt==2:return base|dict(status='HTTP '+str(e.code))
        except (OSError,URLError) as e:
            if attempt==2:return base|dict(status=type(e).__name__)
        except Exception as e:return base|dict(status='parse '+type(e).__name__)
        time.sleep(.4*(attempt+1))

def collect():
    proto=read(OUT/'protocol.json');assert file_sha(ENTRY)==proto['entrypoint_sha256'] and file_sha(OUT/'questions.jsonl')==proto['dataset']['content_sha256'] and read(OUT/'registration.json')['state']=='running'
    qs=rows(OUT/'questions.jsonl');checkpoint=OUT/'source-facts.jsonl';existing=rows(checkpoint) if checkpoint.exists() else []
    known={r['name'] for r in existing};todo=[q for q in qs if q['case_id'] not in known];start=time.monotonic()
    with ThreadPoolExecutor(max_workers=3) as pool,checkpoint.open('a',encoding='utf8') as stream:
        for j,res in enumerate(pool.map(request_one,todo),1):
            stream.write(json.dumps(res,ensure_ascii=False,separators=(',',':'))+'\n');stream.flush()
            if j==1 or j%24==0 or j==len(todo):
                elapsed=time.monotonic()-start;print(f"Handbook {len(known)+j}/{len(qs)} elapsed {elapsed:.1f}s ETA {elapsed*(len(todo)-j)/j:.1f}s",flush=True)
                checked_dir(OUT,40*2**20,operation='矿物条痕采集剩余磁盘')
    assert len({r['name'] for r in rows(checkpoint)})==len(qs)

if __name__=='__main__':
    if sys.argv[1]=='register':prereg(sys.argv[2])
    else:collect()
