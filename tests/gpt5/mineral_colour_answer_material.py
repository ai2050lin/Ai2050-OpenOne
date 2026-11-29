"""Registered-material preparation for the full-answer mineral experiment."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import csv,hashlib,io,json,re,sys,time
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.parse import urlencode

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save
from shared.dist_protocol.test_archive import file_sha
BASE=ROOT/'tests/gpt5/result/real_object_color_shared_units_v1'
OUT=ROOT/'tests/gpt5/result/mineral_full_answer_v1'
METHOD='mineral-complete-forms-and-prefix.v1'
def read(p):return json.loads(p.read_bytes())
def lines(p):return [json.loads(x) for x in p.read_bytes().splitlines()]
def check(token):
    checked_dir(OUT,2*2**30,operation='矿物完整回答查重')
    c=Client(token_file=token);history=[]
    for end,q in [('runs',{'method':METHOD}),('runs',{'method':'real-object-color-shared-exclusive-units.v1'}),('runs',{'q':'矿物'}),('runs',{'q':'完整自由生成'}),('runs',{'q':'句法前缀'}),('history',{'q':'手标本'}),('history',{'q':'完整答色'})]:
        reply=c.request('/'+end+'?'+urlencode(q|dict(limit=40)));history.append(dict(endpoint=end,query=q,total=reply['total'],items=[dict(id=r['id'],title=r.get('title') or r.get('plan',{}).get('title')) for r in reply['items']]))
    assert history[0]['total']==0
    par=read(BASE/'closeout.json');receipt=c.request('/runs/'+par['run']+'/receipt?verify=true');assert receipt['readback_verified'] and receipt['receipt_sha256']==par['receipt']
    assert all(file_sha(Path(par['work'])/a['name'])==a['sha256'] for a in receipt['artifacts'])
    save(OUT/'history.json',dict(time=datetime.now(timezone.utc).isoformat(),queries=history,parent=par['run'],receipt=par['receipt']))
    print([(r['query'],r['total']) for r in history],flush=True)

def candidates():
    """Independent structural groups. Widen coverage of primary sources, never use model outputs."""
    hist=read(OUT/'history.json');old=lines(BASE/'questions.jsonl');plants=ROOT/'tests/gpt5/result'
    previous={q['noun'] for q in old};prior_groups={q['family'] for q in old if q['stage']=='mineral'}
    for name in ('real_object_color_atlas_v1/model-objects','object_color_source_transfer_v1/questions','object_color_form_transfer_v2/questions','plant_alias_organ_v1/questions'):
        for q in lines(plants/(name+'.jsonl')):
            previous.add(q['noun'].lower())
            if q.get('source')=='VG' and q.get('id'):previous.add(q['id'].split('.')[0].replace('_',' '))
    reg=list(csv.DictReader((BASE/'minerals/rruff-2019.csv').open(encoding='utf-8-sig')))
    fam=lambda row:row['Structural Groupname'].lower().strip()
    prior_groups.update(fam(r) for r in reg if r['Mineral Name'].lower() in previous)
    facts={q['name']:q for q in read(BASE/'minerals/inventory.json')['rows']}
    source={}
    for r in reg:
        n=r['Mineral Name'].lower();g=fam(r)
        if not re.fullmatch('[a-z]+',n) or n in previous or not g or 'not in' in g or g in prior_groups or not re.search('Approved|Grandfathered',r['IMA Status'],re.I):continue
        el=set(r['Chemistry Elements'].split());eligible=('O' in el and bool(el&{'Cu','Ni','Cr','Fe'})) or ('O' not in el and bool(el&{'S','Se','Te','As','Sb'}))
        if not eligible:continue
        if n in facts and ('missing' in facts[n]['status']):continue
        source[n]=dict(name=n,group=g,seen_reference=n in facts,elig=eligible)
    # Sample across groups before within-group repeats, favor previously obtained source facts.
    rank=lambda s:hashlib.sha256(('full-answer-3142'+s).encode()).hexdigest()
    gg=defaultdict(list)
    for n,r in source.items():gg[r['group']].append(n)
    groups=sorted(gg,key=rank);names=[]
    for g in groups:gg[g].sort(key=lambda n:(n not in facts,rank(n)))
    for i in range(3):
        names.extend(gg[g][i] for g in groups if i<len(gg[g]))
    return [source[n] for n in names[:450]]

def prepare():
    checked_dir(OUT/'facts',64*2**20,operation='独立矿物组的参照材料')
    from pypdf import PdfReader
    prior={q['name']:q for q in read(BASE/'minerals/inventory.json')['rows']};pool=candidates()
    save(OUT/'reference-pool.json',dict(items=pool))
    rgx=r'\bColou?r\s*:\s*(.*?)\s*(?:Streak|Luster|Lustre|Optical Class|Reflectance)\s*:'
    def fetch(r):
        n=r['name'];dst=OUT/'facts'/(n+'.json');url='https://www.handbookofmineralogy.org/pdfs/'+n+'.pdf'
        if dst.is_file():return read(dst)
        row=r|dict(source=url,accessed=datetime.now(timezone.utc).isoformat())
        if n in prior and prior[n]['status']=='single macro hue':
            row.update(sha256=prior[n]['sha256'],status='prior accepted field',hues=prior[n]['hues'])
        else:
            for trial in range(2):
                try:
                    with urlopen(Request(url,headers={'User-Agent':'AI2050 scientific colour reference'}),timeout=12) as f:b=f.read(3000001)
                    if not b.startswith(b'%PDF') or len(b)>3000000:raise ValueError('PDF unavailable')
                    text=' '.join(PdfReader(io.BytesIO(b)).pages[0].extract_text().split());m=re.search(rgx,text,re.I)
                    row['sha256']=hashlib.sha256(b).hexdigest()
                    if not m or not re.search(r'\b'+re.escape(n)+r'\b',text[:140],re.I):row['status']='unresolved identity or field';break
                    clauses=m[1].strip().lower().split(';')
                    if any(not re.search('section|polish|transmi|thin |reflect|anisotrop|pleochro',v) for v in clauses[1:]):row['status']='unresolved macroscopic alternatives';break
                    body=clauses[0].strip(' .').replace('grey','gray')
                    if re.search('section|polish|transmi|tarnish|reflect|weather|colorless|iridescen|sometimes|may be|spots|mottl',body):row['status']='mixed or nonmacro';break
                    pieces=re.split(r',|\bor\b|\band\b|\bto\b',body)
                    mods=set('light dark dull bright pale deep intense pure rich rather very medium metallic shades of nearly almost apple grass emerald bottle olive pistachio leek forest yellowish bluish grayish blackish silvery lead steel iron silver greenish brownish reddish lavender in various different a typically usually commonly from copper tin smoke'.split())
                    hs=[]
                    for part in pieces:
                        words=re.findall('[a-z]+',part)
                        if not words or words[-1] not in ('green','gray') or not set(words[:-1])<=mods:break
                        hs.append(words[-1])
                    if len(hs)==len(pieces) and len(set(hs))==1:row.update(status='accepted field',hues=[hs[0]])
                    else:row['status']='multicolour or unclear'
                    break
                except Exception as e:
                    if getattr(e,'code',0) in (403,404,410) or trial==1:row['status']='unavailable '+str(getattr(e,'code',type(e).__name__));break
                    time.sleep(.3)
        save(dst,row);return row
    result=[];start=time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as ex:
        for i,r in enumerate(ex.map(fetch,pool),1):
            result.append(r)
            if i==1 or i%35==0:print('source',i,len(pool),'seconds',round(time.monotonic()-start),'ETA',round((time.monotonic()-start)*(len(pool)-i)/i),flush=True)
    save(OUT/'references.json',dict(items=result,registry_sha=file_sha(BASE/'minerals/rruff-2019.csv')))
    print(Counter(r['hues'][0] for r in result if r.get('hues') and r['hues'][0] in ('green','gray')),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='check':check(Path(sys.argv[2]))
    else:prepare()
