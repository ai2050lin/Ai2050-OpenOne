"""Freeze cultivar identities, paired physical references and disjoint name families."""
from collections import Counter,defaultdict
import hashlib
from html import unescape
import json
import re
import sys
import unicodedata
from produce_state_sources import OUT,ROOT
from deploy.test_archive_client import save
from shared.dist_protocol.test_archive import digest,file_sha

UCR='https://avocado.ucr.edu/variety-list'
PEARS='https://www.calpear.com/our-fruit/ripening/'
BANANA='https://www.scielo.br/j/rbeaa/a/hdYJZyNm68TRR4V9YDrG3LH/?format=pdf&lang=en'
COLORS='black blue brown gray green orange pink purple red white yellow'.split()
def read(p):return json.loads(p.read_bytes())
def clean(s):
    return ' '.join(''.join(c for c in unescape(re.sub('<[^>]+>',' ',s)) if unicodedata.category(c)!='Cf').split())
def ucr():
    p=OUT/'ucr-varieties.html';text=p.read_text(encoding='utf8')
    sections=re.split(r'<li\b[^>]*data-accordion-item[^>]*>',text)[1:];out=[];names=set()
    for tag in sections:
        m=re.search(r'<a\s+href="#([^"]+)"[^>]*class="accordion-title"[^>]*>(.*?)</a>',tag,re.S)
        if not m:continue
        anchor,name=m[1],clean(m[2])
        if not re.search('skin colou?r unripe',tag,re.I):continue
        content=clean(re.sub(r'<br\s*/?>',' | ',tag,flags=re.I))
        def get(label):
            z=re.search(r'Skin Colou?r '+label+r'\s*:\s*([^|]+)',content,re.I)
            raw=z[1].strip() if z else ''
            v=re.fullmatch(r'(?:(?:dark|light|pale|deep) )?(black|green|purple|brown|red|yellow|white)',raw,re.I)
            return raw,v[1].lower() if v else None
        a,x=get('Unripe');b,y=get('Ripe')
        assert name not in names;names.add(name)
        out.append(dict(id='UCR:'+anchor,name=name,crop='avocado',genus='Persea',species='americana group',
            colors=[x,y] if x and y else None,raw=[a,b],source=UCR+'#'+anchor,parentage='Botanical or horticultural group; exact species ancestry may be hybrid.'))
    assert sum(r['colors'] is not None for r in out)>60
    save(OUT/'ucr-reference.json',dict(url=UCR,source_sha256=file_sha(p),items=out))
    return out

COLOUR_CUE=re.compile(r'black|blue|brown|gr[ae]y|green|orange|pink|purple|red\b|^red|white|yellow|chocol|ivory|gold|lemon|scarlet|rubin|emerald|ro[sz][sa]|rojo|rubr|rouge|noir|nero|negro|gelb|gial|zold|zöld|verd|weiss|blanc|bianc|lila|belaj|wit\b|zwart|kuro|rosso|shiro|auber[gk]ine|tomat|avocad|pepper|paprika|piment',re.I)
def tokens(name):
    return re.findall('[a-z]+',unicodedata.normalize('NFKD',name.casefold()).encode('ascii','ignore').decode())
def keys(name):
    return {v[:5] for v in tokens(name) if len(v)>=3 and v not in ('the','del','and','van','von','von','der')}
def rank(v):return digest('physical-state-cultivar-1|'+v)

def panel():
    references=[json.loads(s) for s in (OUT/'accessions.jsonl').read_bytes().splitlines()];av=ucr()
    meta=read(OUT/'cgn-sources.json')
    for r in references:r['source']=meta[r['crop']]['page']
    manual=[dict(name='Bartlett',crop='pear',colors=['green','yellow'],source=PEARS,id='CALPEAR:Bartlett'),
            dict(name='Bosc',crop='pear',colors=['brown','brown'],source=PEARS,id='CALPEAR:Bosc'),
            dict(name='Cavendish',crop='banana',colors=['green','yellow'],source=BANANA,id='BANANA:Cavendish')]
    pinned={'Hass','Fuerte','Reed','Bacon','Pinkerton','Gwen'}
    calibrate=manual+[r for r in av if r['name'] in pinned and r['colors']]
    assert len(calibrate)>=7
    rows=references+av
    modes={}
    for crop in sorted({r['crop'] for r in rows}):
        cc=Counter(tuple(r['colors']) for r in rows if r['colors'] and r['crop']==crop)
        modes[crop]=cc.most_common(1)[0][0]
    counted=Counter((r['crop'],' '.join(tokens(r['name']))) for r in rows if r['name'])
    grouped=defaultdict(list)
    blocked=set().union(*(keys(r['name']) for r in calibrate))
    for r in rows:
        name=r['name']
        if not r['colors'] or counted[r['crop'],' '.join(tokens(name))]!=1 or not re.fullmatch(r"[A-Za-z][A-Za-z' -]{1,34}",name):continue
        if COLOUR_CUE.search(name) or not keys(name) or keys(name)&blocked or name.lower() in ('local','landrace','selection','cultivar'):continue
        crop=r['crop'];pair=tuple(r['colors'])
        label=('stable' if pair[0]==pair[1] else 'changed') if crop=='avocado' else ('modal' if pair==modes[crop] else 'exception')
        grouped[crop,label].append(r)
    used=set(blocked);pool={};counts={}
    # Reserve rare classes before drawing common ones. Shared name roots stay in only one sampled entity.
    for cell,items in sorted(grouped.items(),key=lambda part:(len(part[1]),part[0])):
        selected=[]
        remaining=sorted(items,key=lambda r:rank(r['id']))
        colours=Counter()
        while remaining and len(selected)<24:
            remaining=[r for r in remaining if not used & keys(r['name'])]
            if not remaining:break
            r=min(remaining,key=lambda obj:(colours[tuple(obj['colors'])],rank(obj['id'])))
            selected.append(r);used.update(keys(r['name']));colours[tuple(r['colors'])]+=1
        pool[cell]=selected;counts['/'.join(cell)]=dict(eligible=len(items),selected=len(selected))
    panel=[]
    for r in calibrate:panel.append(r|dict(stage='calibration',stratum='familiar',family_key=' '.join(tokens(r['name']))))
    for (crop,bucket),items in pool.items():
        for i,r in enumerate(sorted(items[:2*(len(items)//2)],key=lambda v:digest('split|'+v['id']))):
            panel.append(r|dict(stage=['discovery','held'][i%2],stratum=bucket,family_key=' '.join(tokens(r['name']))))
    for name,late,page in [('Ataulfo','yellow','https://www.mango.org/wp-content/uploads/2017/10/Mango_Handling_and_Ripening_Protocol_Eng.pdf'),('Keitt','green','https://www.mango.org/wp-content/uploads/2025/08/NMB-Mango-Varieties-July-2025.pdf')]:
        panel.append(dict(id='NMB:'+name,crop='mango',name=name,colors=['green',late],source=page,
                          stage='family-transfer',stratum='new botanical family',family_key=name.lower()))
    assert len({r['id'] for r in panel})==len(panel)
    save(OUT/'panel.json',panel)
    save(OUT/'panel-selection.json',dict(strata=counts,modes=modes,calibration=len(calibrate),calibration_sources=[PEARS,BANANA,UCR],by_stage=Counter(p['stage'] for p in panel),
        family_scope='No normalized 5-character token root shared across sampled cultivar identities outside calibration. Crop holdback follows a distinct commercial-produce calibration. Genetic relatives not identifiable from names alone.'))
    print('Panel:',counts,Counter(p['stage'] for p in panel),[(p['name'],p['colors']) for p in calibrate])

if __name__=='__main__':panel()
