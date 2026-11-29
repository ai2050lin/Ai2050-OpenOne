"""Collect source identity and normalized macroscopic colour facts for hand specimens."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import csv
import io
import json
from pathlib import Path
import re
import sys
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save

OUT=ROOT/'tests/gpt5/result/real_object_color_shared_units_v1/minerals'
NAMES="""malachite atacamite brochantite libethenite olivenite euchroite pseudomalachite
antlerite posnjakite langite cornwallite cornubite conichalcite austinite duftite mottramite
torbernite metatorbernite zeunerite metazeunerite cuprosklodowskite tyrolite bayldonite
kolwezite rosasite annabergite garnierite nepouite gaspeite zaratite nullaginite
clinoatacamite paratacamite botallackite atacamite atacamite brochantite dioptase
chrysocolla celadonite glauconite epidote clinozoisite zoisite actinolite tremolite
diopside hedenbergite chrome-diopside uvarovite grossular andradite vesuvianite
serpentine antigorite chrysotile lizardite chlorite clinochlore chamosite prehnite
pumpellyite jadeite nephrite olivine forsterite fayalite vivianite ludlamite
variscite wavellite pyromorphite mimetite adamite strengite phosphophyllite
turquoise planerite faustite pseudowavellite brazilianite childrenite arthurite
mixite agardite olivine aerugite eskolaite aerinite chromium chloritoid aegirine
galena stibnite molybdenite arsenopyrite bismuthinite acanthite argentite chalcocite
digenite djurleite covellite bornite pyrite marcasite pyrrhotite chalcopyrite
berthierite boulangerite jamesonite zinkenite plagionite semseyite andorite
freieslebenite jordanite meneghinite heteromorphite gratonite bournonite
seligmannite aikinite cosalite kobellite pavonite lillianite hammarite aikinite
enargite luzonite famatinite tetrahedrite tennantite freibergite germanite
stannite gallite briartite renierite colusite carrollite linnaeite siegenite
skutterudite cobaltite gersdorffite safflorite loellingite rammelsbergite
nickeline breithauptite ullmannite sperrylite laurite erlichmanite
millerite pentlandite heazlewoodite polydymite vaesite bravoite arsenic
antimony bismuth tellurium selenium graphite silver platinum palladium iridium
osmium ruthenium rhodium tantalum tungsten iron magnetite hematite ilmenite
rutile chromite cassiterite wolframite scheelite manganite pyrolusite goethite
argentopyrite algodonite domeykite naumannite clausthalite altaite hessite
petzite sylvanite calaverite nagyagite tetradymite tellurobismuthite
quartz gypsum halite talc orthoclase microcline calcite aragonite dolomite
fluorite baryte olivine sphalerite cinnabar realgar orpiment azurite""".split()

PALETTE=set('black white red orange yellow green blue purple pink brown gray'.split())
def lookup(name):
    dest=OUT/'facts'/f'{name}.json'
    if dest.exists():return json.loads(dest.read_bytes())
    url='https://www.handbookofmineralogy.org/pdfs/'+name+'.pdf'
    rec=dict(name=name,url=url,accessed=datetime.now(timezone.utc).isoformat())
    for trial in range(3):
        try:
            with urlopen(Request(url,headers={'User-Agent':'AI2050 scientific colour reference'}),timeout=16) as h:
                b=h.read(3_000_001)
            assert b.startswith(b'%PDF') and len(b)<=3_000_000
            from pypdf import PdfReader
            reader=PdfReader(io.BytesIO(b));s=' '.join(reader.pages[0].extract_text().split())
            # Only store derived, normalized facts, source checksums and short identifiers.
            title=re.search(r'\b'+re.escape(name)+r'\b',s[:140],re.I)
            match=re.search(r'\bColou?r\s*:\s*(.*?)\s*(?:Streak|Luster|Lustre|Optical Class|Reflectance)\s*:',s,re.I)
            group=re.search(r'Mineral Group:\s*([\w -]{2,48}?)(?: group| series)\b',s,re.I)
            rec.update(sha256=hashlib.sha256(b).hexdigest(),title_match=bool(title),group=group[1].strip().lower() if group else None)
            if not title or not match:rec['status']='unresolved text';break
            # A conservative one-hue endpoint. Reject conflicting colours, unrecognized
            # descriptors, and polished/transmitted conditions preceding the first separator.
            clauses=match[1].lower().split(';')
            if any(not re.search('section|polish|transmi|thin |reflect|anisotrop|pleochro',v) for v in clauses[1:]):
                rec['status']='additional macroscopic description';break
            segment=clauses[0].strip(' .').replace('grey','gray')
            if re.search('section|polish|transmi|oxidiz|tarnish|thin |reflect|weather',segment):
                rec['status']='condition dependent';break
            parts=re.split(r',|\bor\b|\band\b|\bto\b',segment)
            heads=[];allowedmods=set('light dark dull bright pale deep intense pure rich rather very medium metallic shades of nearly almost apple grass emerald bottle olive pistachio leek forest yellowish bluish grayish blackish silvery lead steel iron silver greenish brownish reddish lavender in various different a typically usually commonly from copper tin smoke'.split())
            for part in parts:
                words=re.findall('[a-z]+',part);hue=words[-1] if words else ''
                if hue not in PALETTE or not set(words[:-1])<=allowedmods:break
                heads.append(hue)
            rec['hues']=sorted(set(heads))
            rec['status']='single macro hue' if len(heads)==len(parts) and len(set(heads))==1 else 'multicolour or unresolved'
            break
        except HTTPError as e:
            if e.code in (403,404,410):rec['status']='missing '+str(e.code);break
            if trial==2:rec['status']='unavailable '+str(e.code)
        except Exception as e:
            if trial==2:rec['status']='unavailable '+type(e).__name__
        time.sleep(0.3)
    save(dest,rec);return rec

def main():
    from collections import Counter
    checked_dir(OUT/'facts',64*2**20,operation='矿物外观基本色与矿物组资料')
    qfile=OUT/'center-query.json'
    c=Client(token_file=Path(sys.argv[1]));queries=[]
    for endpoint,q in [('runs',{'method':'real-object-color-shared-exclusive-units.v1'}),('runs',{'q':'矿物颜色'}),('history',{'q':'矿物颜色'})]:
        r=c.request('/'+endpoint+'?'+urlencode(q|dict(limit=40)))
        queries.append(dict(query=q,endpoint=endpoint,total=r['total'],matches=[x['id'] for x in r['items']]))
    save(qfile,queries)
    names=set(NAMES)
    registry=OUT/'rruff-2019.csv'
    if registry.exists():
        # Extend the initial convenience pool using chemistry and structural identity only.
        # These are selection strata, not predictions or colour references.
        with registry.open(encoding='utf-8-sig') as fh: entries=list(csv.DictReader(fh))
        for side in ['oxygen','chalcogen']:
            groups={}
            for row in entries:
                name=row['Mineral Name'].lower();el=set(row['Chemistry Elements'].split())
                cl=row['Structural Groupname'].strip()
                if not re.fullmatch('[a-z]+',name) or name in names or not cl or 'not in' in cl.lower():continue
                if not re.search('Approved|Grandfathered',row['IMA Status'],re.I):continue
                if side=='oxygen' and not ('O' in el and el&{'Cu','Ni','Cr'}):continue
                if side=='chalcogen' and not (el&{'S','Se','Te'} and 'O' not in el):continue
                groups.setdefault(cl,[]).append(name)
            h=lambda n:hashlib.sha256(('3141-mineral-'+n).encode()).hexdigest()
            pool=[n for group in groups.values() for n in sorted(group,key=h)[:3]]
            names.update(sorted(pool,key=h)[:140])
    names=sorted(names)
    save(OUT/'source-pool.json',{'names':names,'registry_sha256':hashlib.sha256(registry.read_bytes()).hexdigest() if registry.exists() else None})
    print('source query',[(q['query'],q['total']) for q in queries],len(names),flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows=[]
        for i,row in enumerate(pool.map(lookup,names),1):
            rows.append(row)
            if i%20==0:print('mineral records',i,len(names),flush=True)
    print(Counter(r['status'] for r in rows),Counter(tuple(r.get('hues',[])) for r in rows if r['status']=='single macro hue'),flush=True)
    save(OUT/'inventory.json',dict(rows=rows,source='Handbook of Mineralogy, Mineralogical Society of America, macroscopic body colour, first clause. No images or source page reproduced.',provenance='https://handbookofmineralogy.org/'))
if __name__=='__main__':main()
