"""Register and check new physical-state reference sources against existing colour records."""
from collections import Counter,defaultdict
from io import BytesIO
from pathlib import Path
from urllib.parse import urlencode,urljoin,urlsplit
from urllib.request import Request,urlopen
import gzip,hashlib,html,json,os,re,shutil,sys

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from vaw_state_colour import Client,checked_dir,digest,file_sha,read,save,write,validate_plan,runtime_identity
from cgn_produce_colours import sheets, observations
from fresh_identity_view import PAGE,render

ENTRY=ROOT/'tests/gpt5/real_state_source_match.py'
RESULT=ROOT/'tests/gpt5/result'
DEST={'henna':RESULT/'henna_reference_match_v1','fruit':RESULT/'fruit_observation_time_v1'}
METHOD={'henna':'henna-primary-replication-conditions.v1','fruit':'fruit-colour-observation-clock.v1.1'}
WHY={'henna':'首次逐表比对另一批实采指甲花叶的水提、试液和色名，识别综述中重复的颜色与 pH 记录。','fruit':'把已存的同份种质同次试验的幼熟果色，与新查的开花、坐果和收获时间性状逐格联接，查明果色观察时是否有独立的时间依据。'}
SOURCES={
    'Thomas 2018':'https://ijcrt.org/papers/IJCRT1134587.pdf',
    'Shinde and Akole 2023':'https://www.ijariit.com/manuscripts/v9i2/V9I2-1216.pdf',
    'Dara et al. 2024':'https://uniquepubinternational.com/journals/index.php/jpmhs/article/download/103/94',
    'Chemistry Studies 2021':'https://www.chemistryjournal.in/assets/archives/2021/vol5issue2/6-1-31-554.pdf'}
BASE='https://cgn.websites.wur.nl/Website/downloads/'
CROPS={'tomato':37,'pepper':38,'eggplant':39}
RULES={
 'henna':'Fixed four literature documents, public inspection of selected portions before registration. Compare all six (original solution identity, reported pH, published colour words) cells of henna and turmeric against the new market-powder report, separate hibiscus due to solvent change. Compound red brown stays compound. Exact pH vs same named solvent at nearby pH distinguished; no smoothing. If the study has new local materials, photographs and differing measurements, label as separately reported observations using a related method, not verified independence of specimens/observers. Review articles and seven identical pre-extract pH values cannot serve as second physiological measurement. Brown in unspecified base, post-titration endpoints or different sample processing cannot confirm the exact orange-to-brown at 7.0→10.1 result. Count all matches, heterogeneity and ambiguous conditions, no generalization from one crop. Chemistry comparison descriptive only; no GPU unless both endpoints independently corroborated, plus the previous real behaviour and independent family gates. Retain source download hashes, metadata checks, data-only transcription and gap reasons. No redistribution of publication files.',
 'fruit':'Inspect all crop-specific CGN public traits whose labels contain flowering time, fruit set time, fruit set begin, ripening time, days to, maturity time, harvest time, first harvest or early maturity, ignoring generic health, accession year and catalog entry dates. Check each archive method scale and time origin; distinguish day counts and calendar dates from ordinal score or time-of-year. Join by EXACT accession AND experiment to already archived early and mature fruit colour cells. Count time data availability including labels, observed colour pairs, and >=2 distinct experiments per accession; never match phenotype by year only. Independently time-verified colour pairs require explicit timing of both colour observations tied to the same sampling event/fruit or declared defined sampling interval, not just plant first flowering or first harvest; if identifiable dates are absent, mark the gap. Classify and retain original codes and cell addresses, preserve missing/uninterpretable and cases with contrary colours. No synthetic timestamps. One accession is not one independently identified fruit; three related crops do not create twelve families. Previously opened data, descriptive coverage; CPU only. Up to 160 MiB incremental. No upload of raw workbooks unless permissions known; retain relevant factual cells, hashes and source permalinks.'}

def get(url,limit=8*2**20):
    with urlopen(Request(url,headers={'User-Agent':'AI2050 research on plant colour observations'}),timeout=20) as resp:data=resp.read(limit+1)
    if len(data)>limit:raise ValueError('source exceeds declared acquisition size')
    return data

def freeze(mode,token,history_only=False):
    out=DEST[mode];checked_dir(out,180*2**20,operation=WHY[mode]);cl=Client(token_file=token);hits=[]
    terms=(['指甲花','提取液','phenology-independent','同一常见物名'] if mode=='henna' else ['开花时间','果皮','采收时间','品种往年','成熟果色'])
    for key,term in [('method',METHOD[mode])]+[('q',v) for v in terms]:
        res=cl.request('/runs?'+urlencode({key:term,'limit':45}));hits.append(dict(term=term,total=res['total'],items=[(i['id'],i.get('title','')) for i in res['items']]))
    parents={}
    for folder in ['pigment_ph_naming_v1','pigment_ph_naming_v1/specificity']:
        record=read(RESULT/folder/'closeout.json');ack=cl.request('/runs/'+record['run']+'/receipt?verify=true')
        assert ack['readback_verified'] and ack['receipt_sha256']==record['receipt'];parents[record['run']]=record['receipt']
    if mode=='fruit':
        for r in read(RESULT/'produce_state_colour_v1/closeout.json').values():
            ack=cl.request('/runs/'+r['run']+'/receipt?verify=true');assert ack['readback_verified'] and ack['receipt_sha256']==r['sha'];parents[r['run']]=r['sha']
        old=RESULT/'routine-work/run-rhc3oppl'
        receipt=read(old/'server-receipt.json');failure=cl.request('/runs/'+receipt['run_id']+'/receipt?verify=true')
        assert failure['receipt_sha256']==receipt['receipt_sha256'] and 'NoneType' in (old/'output.log').read_text('utf8')
        parents[receipt['run_id']]=receipt['receipt_sha256']
    save(out/'history.json',dict(hits=hits,parents=parents,increment=WHY[mode]));assert hits[0]['total']==0
    if history_only:
        print([(i['term'],i['total']) for i in hits],flush=True);return
    q=([dict(case_id=k,url=v) for k,v in SOURCES.items()] if mode=='henna' else [dict(case_id=c,url=urljoin(BASE,f'DownloadCnr{i}.htm')) for c,i in CROPS.items()])
    write(out/'questions.jsonl',q);h=file_sha(out/'questions.jsonl');code=file_sha(ENTRY);rule=RULES[mode]
    base=read(RESULT/'carrot_tissue_colour_v1/plan.json')
    p=base|dict(title='指甲花叶的橙褐变色能否由独立来源复核？' if mode=='henna' else '幼果和熟果的颜色标注有可核对的实际观察时间吗？',
        objective=WHY[mode],hypothesis='实物的状态与色名可由来源和测量时点独立约束。',principle=rule,criteria=rule,alternatives='底本复用、命名歧义、观察部位与取样时点偏差。',entrypoint_sha256=code,execution_args=[mode],
        dataset=base['dataset']|dict(id=METHOD[mode]+'-sources',case_count=len(q),content_sha256=h,questions_file_sha256=h,exposure='Partially inspected literature and previously opened colour archive. No confirmatory blind test.',split_manifest_sha256=digest(q)),
        acquisition=base['acquisition']|dict(model_id='Primary physical observations (CPU)',model_snapshot=digest(q),entrypoint_sha256=code,questions_file_sha256=h,inputs_sha256=h,code_sha256=code,
            precision='published names, numerical values and categories',capture=dict(layers=['publication or workbook'],readouts=['source observation'],boundary='raw observation and source limitations'),seed=3181,environment_sha256=digest(runtime_identity()),generation=dict(script_args=[mode],model_forward=False)),
        analysis=dict(method_version=METHOD[mode],code_sha256=code,scoring_sha256=digest(rule),selection=dict(rules=rule,history=file_sha(out/'history.json')),required_artifact_roles=['questions','case_results','evidence','results']))
    validate_plan(p);save(out/'plan.json',p);print([(i['term'],i['total']) for i in hits],flush=True)

if __name__=='__main__' and sys.argv[1] in ('search','freeze'):
    freeze(sys.argv[2],sys.argv[3],sys.argv[1]=='search')

def sha(data):return hashlib.sha256(data).hexdigest()

PH1=[1.3,2.4,7.0,8.4,10.1,13.0];PH2=[1.2,2.0,7.0,8.6,10.0,13.2]
SOLUTES=['hydrochloric acid','vinegar','water','sodium bicarbonate','aqueous ammonia','sodium hydroxide']
PRIMARY={
 'henna':[['light green','dull green','orange','bright orange','light brown','brown'],['light yellow','orange','orange','red','dark red','red brown']],
 'turmeric':[['violet','fluorescent yellow','fluorescent yellow','orange','dark orange','dark orange'],['red','light yellow','light green','yellow','light orange','orange']],
 'hibiscus':[['dark pink','light pink','violet','light violet','pale yellow','pale yellow'],['pink','pink','light pink','pale yellow','brown','green']]}
PREF=[7.38,6.54,5.19,5.06,5.30,3.96,6.60]
def canonical_color(label):
    return ' '.join('purple' if v=='violet' else v for v in label.split() if v not in ('bright','fluorescent','light','pale','dark','dull'))

def verified_pdf(key):
    from handbook_streak_registry import PdfReader
    urls=[SOURCES[key]]
    if key=='Shinde and Akole 2023':urls+=['https://s3.ap-southeast-1.wasabisys.com/ijmanuscripts/manuscripts/v9i2/V9I2-1216.pdf']
    if key=='Dara et al. 2024':urls+=[SOURCES[key]+'/106']
    gaps=[]
    for u in urls:
        try:
            raw=get(u);doc=PdfReader(BytesIO(raw));pages=[p.extract_text(extraction_mode='layout').casefold() for p in doc.pages]
            text=' '.join(' '.join(pages).split())
            requirements={
                'Thomas 2018':['ijcrt1134587','prussian','fluorescent'],
                'Shinde and Akole 2023':['shinde','akole','v9i2-1216','pune','change in colours of henna','dark red'],
                'Dara et al. 2024':['dara','7.38','6.54','5.19','5.06','5.30','3.96','6.60'],
                'Chemistry Studies 2021':['makurdi','brown','yellow','lawsonia']}
            if not all(k in text for k in requirements[key]):raise ValueError('original title/table fingerprint did not validate')
            if key=='Thomas 2018':
                assert sha(raw)==read(RESULT/'pigment_ph_naming_v1/source-identity.json')['sha256']
            matches=[(i+1,p) for i,p in enumerate(pages) if (key=='Thomas 2018' and 'prussian' in p) or (key=='Shinde and Akole 2023' and '10' in p and 'dark red' in p and 'nahco' in p and '13.2' in p) or (key=='Dara et al. 2024' and '3.96' in p) or (key=='Chemistry Studies 2021' and 'brown' in p and 'yellow' in p)]
            if not matches:raise ValueError('no numeric reference or observed hue page')
            cells=[line.strip() for _,p in matches for line in p.splitlines() if re.search('henna|heena|turmeric|dark red|brown|fluorescent|[0-9]\\.[0-9]',line) and len(line.strip())<340]
            return dict(url=u,sha256=sha(raw),pages=[i for i,p in matches],retries=gaps,field_line_hash=digest(cells),bytes=len(raw)),matches
        except Exception as exc:gaps.append(dict(url=u,error=repr(exc)))
    return dict(url=None,missing=gaps),[]

def henna(w):
    sources={};parts={}
    for key in SOURCES:
        sources[key],parts[key]=verified_pdf(key);print(key,sources[key],flush=True)
    # Both authors' original tables were also inspected via the publication's web entry.
    # Keep browser transcription distinct from a byte-verified original.
    rec=[]
    for n,groups in PRIMARY.items():
        for ix,(low,high) in enumerate(zip(*groups)):
            rec.append(dict(case_id=n+'/'+SOLUTES[ix],material=n,solution=SOLUTES[ix],pH=[PH1[ix],PH2[ix]],exact_pH=PH1[ix]==PH2[ix],
                word_2018=low,word_2023=high,same_basic=canonical_color(low)==canonical_color(high),same_literal=low==high,
                heat_water_comparison=n!='hibiscus',compound=len(canonical_color(high).split())!=1,source_pages=[29,254],hashes_verified=all(sources[k].get('sha256') for k in list(SOURCES)[:2])))
    texts=[' '.join(' '.join(p for _,p in parts[k]).split()) for k in ['Thomas 2018','Dara et al. 2024']]
    duplicate_ph=[x for x in PREF if all(re.search(r'(?<!\d)'+re.escape(f'{x:.2f}')+r'(?!\d)',t) for t in texts)]
    docs=dict(original_2018=dict(method='boiled water leaf extract',endpoint='test solution before adding extract'),
        field_2023=dict(method='purchased powders, boiled water, separate photo for boiled henna',endpoint='test solution before adding extract',locality='Pune',cites_method_2018=True,observer_or_cultivar_ids=None,raw_extract_pH=[5.2,6.4,6.0]),
        review_2024=dict(matching_raw_pH_vector=duplicate_ph,source_2018_vector=PREF,decision='No separately documented new specimen for this table. Treat as linked evidence; matching values do not prove copying.'),
        other_2021=dict(locality='Makurdi',method='water maceration for four hours',acid='yellow',base='brownish',neutral=None,numeric_pH_for_named_pair=None))
    save(w/'sources.json',sources);save(w/'provenance.json',docs);write(w/'case_results.jsonl',rec)
    stats={n:dict(cells=6,same=sum(r['same_basic'] for r in rec if r['material']==n),raw_exact=sum(r['same_literal'] for r in rec if r['material']==n)) for n in PRIMARY}
    return dict(by_material=stats,duplicate_values=len(duplicate_ph),replicated_neutral_to_alkaline=False,exact_numeric_neutral=[r for r in rec if r['exact_pH']],count=18,semantic_status='cross-study published colour comparison; methods and measured pHs differ'),['sources.json','provenance.json']

def fruit(w):
    local=RESULT/'produce_state_colour_v1';cat=read(local/'cgn-sources.json');events=defaultdict(lambda:defaultdict(list));sources={};timemethods={};color_methods={};unavailable=[];schemas={}
    for crop,idx in CROPS.items():
        catalog=cat[crop]
        for role in ('early','late'):
            it=catalog['files'][role];assert file_sha(local/it['file'])==it['sha256']
            db=sheets(local/it['file']);values,desc,_=observations(db)
            color_methods[crop+'/'+role]=desc
            schemas[crop+'/'+role]=dict(data_headers=db['data'][:2],other_sheets=list(db),n=len(values))
        url=catalog['page'];sourced={}
        try:raw=get(url);assert crop in raw.decode('latin1').lower()
        except Exception as exc:unavailable.append([crop,url,repr(exc)]);continue
        links=re.findall(r'<a[^>]*href\s*=\s*["\']([^"\']+)["\'][^>]*>(.*?)</a>',raw.decode('latin1'),re.I|re.S)
        opts=[]
        for href,label in links:
            label=' '.join(html.unescape(re.sub('<[^>]*>',' ',label)).lower().split())
            if not any(s in label for s in ('flowering time','fruit set time','fruit set begin','ripening time','days to','maturity time','harvest time','first harvest','early maturity')):continue
            link=urljoin(url,href)
            if urlsplit(link).hostname!='cgn.websites.wur.nl':raise ValueError('unexpected source')
            opts.append((label,link))
        if not opts:unavailable.append([crop,url,'no eligible trait link'])
        for trait,u in opts:
            try:
                data=get(u);db=sheets(BytesIO(data))
                method={r['A']:r.get('C','') for _,r in db['methods'][1:]};exps={r['A']:r for _,r in db['experiments'][1:]}
                head=db['data'][0][1];exp=db['data'][1][1];seen=set();counts=Counter();current={}
                for row,record in db['data'][2:]:
                    for col,value in record.items():
                        if col=='A' or not value:continue
                        m=head[col];e=exp[col];key=(record['A'],e)
                        assert e in exps and m in method and key not in seen
                        seen.add(key);counts[m]+=1
                        current[key]=dict(trait=trait,method=m,value=value,cell=col+row)
                for key,v in current.items():events[crop][key].append(v)
                sourced[trait]=dict(url=u,sha256=sha(data),bytes=len(data),cells=len(seen),method_counts=dict(counts))
                timemethods[crop+'/'+trait]=method
            except Exception as exc:unavailable.append([crop,trait,repr(exc)])
        sources[crop]=dict(url=url,page_sha=sha(raw),traits=sourced)
        print(crop,[(k,v['cells']) for k,v in sourced.items()],flush=True)
    rows=[];allobs=defaultdict(dict);names={}
    for line in (local/'accessions.jsonl').read_text('utf8').splitlines():
        a=json.loads(line);names[a['id']]=a['name']
    # Reconstruct the intersection including rejected and unidentifiable hue codes; compare exact colours to parent file.
    original={}
    with gzip.open(local/'paired-source-cells.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            r=json.loads(line);original[r['crop'],r['id'],r['experiment']]=tuple(r[k]['raw'] if r[k] else None for k in ('early','late'))
    counts={}
    for crop in CROPS:
        a,b=[observations(sheets(local/cat[crop]['files'][side]['file']))[0] for side in ('early','late')]
        for key in sorted(a.keys()|b.keys()):
            name,ex=key;early,late=a.get(key),b.get(key);matched=events[crop].get(key,[])
            assert original[crop,name,ex]==tuple(v['raw'] if v else None for v in (early,late))
            rows.append(dict(case_id='/'.join((crop,name,ex)),crop=crop,accession=name,cultivar=names.get(name,''),experiment=ex,early=early,late=late,phenology=matched,
                has_basic_pair=bool(early and late and early['colour'] and late['colour']),linked_colour_dates=None,
                clock_gap='Colour spreadsheets identify accession, trial and trait method. No observation-day pair or individual fruit ID identified for these two cells.'))
        rs=[r for r in rows if r['crop']==crop];timed=[r for r in rs if r['phenology'] and r['has_basic_pair']];freq=Counter(r['accession'] for r in timed)
        counts[crop]=dict(any_color_cell=len(rs),both_color_cells=sum(bool(r['early'] and r['late']) for r in rs),basic_pair=sum(r['has_basic_pair'] for r in rs),any_phenology=sum(bool(r['phenology']) for r in rs),basic_and_phenology=len(timed),accessions=len(freq),repeated_accessions=sum(n>=2 for n in freq.values()),experiments=len({r['experiment'] for r in timed}))
    assert len(rows)==len(original)
    # Never silently mark an explicit sampling interval as absent.
    candidate_phrases={k:[(m,v) for m,v in vals.items() if re.search(r'\b(days?|date|week|anthesis|after flowering)\b',v,re.I)] for k,vals in color_methods.items()}
    clock_review=any(candidate_phrases.values())
    save(w/'sources.json',sources);save(w/'provenance.json',dict(time_methods=timemethods,color_methods=color_methods,color_schemas=schemas,exceptions=unavailable,color_method_clock_flags=candidate_phrases))
    write(w/'case_results.jsonl',rows)
    return dict(counts=counts,source_gaps=unavailable,clock_candidate_review_required=clock_review,independently_dated_pairs=None if clock_review else 0,count=len(rows),parent_paired_cells=len(original)),['sources.json','provenance.json']

def run(mode):
    w=Path(os.environ['AI2050_TEST_WORK_DIR']);out=DEST[mode];qs=Path(os.environ['AI2050_TEST_QUESTIONS'])
    reg=read(qs.parent/'review.json');assert reg['server_run_id'] and file_sha(qs)==read(out/'plan.json')['dataset']['questions_file_sha256']
    print('Start',mode,flush=True)
    s,names=(henna if mode=='henna' else fruit)(w)
    s.update(run=reg['server_run_id'],model_forward=False,interventions=0)
    save(w/'conclusion.json',s);shutil.copyfile(out/'history.json',w/'history.json')
    save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role='evidence' if n in names else 'reproducibility',retention='important') for n in names+['history.json']]))
    print(s,flush=True)

if __name__=='__main__' and sys.argv[1] in ('henna','fruit'):run(sys.argv[1])
